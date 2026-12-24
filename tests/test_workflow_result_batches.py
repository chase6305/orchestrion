"""Opt-in SQLite group commits keep device barriers and recovery conservative."""

import asyncio
import math
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from orchestrion.workflow import (
    Action,
    Node,
    NodeStatus,
    Resource,
    ResourceClaim,
    RunStatus,
    SQLiteJournal,
    Workflow,
    WorkflowEngine,
)


@pytest.mark.parametrize("value", [False, 0, -1, 1.5])
def test_result_batch_size_requires_a_positive_integer_before_open(tmp_path, value):
    path = tmp_path / "cell.db"
    with pytest.raises(ValueError, match="result_batch_size"):
        SQLiteJournal(path, result_batch_size=value)
    assert not path.exists()


@pytest.mark.parametrize("size", [None, 1, 2, 3, 32])
def test_success_batches_obey_the_limit_and_commit_before_wait(tmp_path, size):
    """One admission, one dispatch and one or more result commits."""
    path = tmp_path / "cell.db"
    names = ["d", "b", "c", "a", "e"]
    graph = Workflow(tuple(Node(name, "echo") for name in names))
    calls = []

    async def scenario():
        async def echo(context, inputs):
            calls.append(context.node_id)
            return context.node_id

        actions = [Action("echo", echo)]
        options = {} if size is None else {"result_batch_size": size}
        with SQLiteJournal(path, max_events_per_run=4, **options) as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                log = []
                journal._db.set_trace_callback(log.append)
                try:
                    run = engine.submit(graph, idempotency_key="once")
                    result = await run.wait(2)
                finally:
                    journal._db.set_trace_callback(None)
                assert result.status == RunStatus.SUCCEEDED
                assert log.count("COMMIT") == 2 + math.ceil(len(names) / (size or 1))
                assert [e["node_id"] for e in journal.events(run.run_id)] == [
                    *names[-3:],
                    None,
                ]
                with closing(sqlite3.connect(path)) as reader:
                    assert reader.execute("SELECT status FROM runs").fetchone() == (
                        "succeeded",
                    )
                    assert reader.execute(
                        "SELECT count(*) FROM nodes WHERE status='succeeded'"
                    ).fetchone() == (len(names),)

        # The batch size is local to the writer, not part of a submission key.
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                restored = engine.submit(graph, idempotency_key="once")
                assert await restored.wait(2) == result
                assert calls == names

    asyncio.run(scenario())


@pytest.mark.parametrize("checkpoint", [False, True])
def test_partial_batch_does_not_wait_for_a_slow_peer(tmp_path, checkpoint):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def action(context, inputs):
            if context.node_id == "slow":
                if checkpoint:
                    context.checkpoint({"ticket": 1})
                entered.set()
                await asyncio.wait_for(release.wait(), 2)

        with SQLiteJournal(tmp_path / "cell.db", result_batch_size=8) as journal:
            async with WorkflowEngine(
                [Action("run", action)], journal=journal
            ) as engine:
                run = engine.submit(
                    Workflow((Node("fast", "run"), Node("slow", "run")))
                )
                try:
                    await asyncio.wait_for(entered.wait(), 1)
                    assert not run.done
                    assert not journal._db.in_transaction
                    events = journal.events(run.run_id)
                    assert [e["kind"] for e in events[3:]] == (
                        ["settled", "checkpoint"] if checkpoint else ["settled"]
                    )
                    assert events[3]["node_id"] == "fast"
                finally:
                    release.set()
                assert (await run.wait(2)).status == RunStatus.SUCCEEDED

    asyncio.run(scenario())


@pytest.mark.parametrize("checkpoint", [False, True])
def test_hard_exit_keeps_claims_for_every_uncommitted_result(tmp_path, checkpoint):
    """A checkpoint in d must commit c first. The first pair is already durable."""
    path = tmp_path / "cell.db"
    script = """
import asyncio, os, sys
from orchestrion.workflow import (
    Action, Node, Resource, ResourceClaim, SQLiteJournal, Workflow, WorkflowEngine,
)

async def step(context, inputs):
    if context.node_id == "d":
        if sys.argv[2] == "checkpoint":
            context.checkpoint({"ticket": "accepted"})
        os._exit(73)
    return context.node_id

async def main():
    action = Action("step", step, (ResourceClaim("arm"),))
    graph = Workflow(tuple(Node(name, "step") for name in "abcd"))
    resources = [Resource("arm", 4)]
    with SQLiteJournal(sys.argv[1], result_batch_size=2) as journal:
        async with WorkflowEngine([action], resources, journal=journal) as engine:
            await engine.submit(graph, idempotency_key="cycle").wait(3)

asyncio.run(main())
"""
    stage = "checkpoint" if checkpoint else "exit"
    child = subprocess.run(
        [sys.executable, "-c", script, str(path), stage],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert child.returncode == 73, child.stderr

    async def recover():
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [], [Resource("arm", 4)], journal=journal
            ) as engine:
                run = engine.get_run_by_key("cycle")
                result = await run.wait(1)
                assert result.status is RunStatus.NEEDS_ATTENTION
                assert list(result.nodes) == list("abcd")
                pending = "d" if checkpoint else "cd"
                for name, node in result.nodes.items():
                    if name in pending:
                        assert node.status is NodeStatus.UNKNOWN
                    else:
                        assert node.status is NodeStatus.SUCCEEDED
                        assert node.output == name
                assert result.nodes["d"].checkpoint == (
                    {"ticket": "accepted"} if checkpoint else None
                )
                snapshot = engine.resource_snapshot()
                assert snapshot["resources"]["arm"]["used"] == len(pending)
                assert set(snapshot["quarantined"]) == {
                    run.operation_id(name) for name in pending
                }
                assert engine.prune_idempotency_keys(0) == 0

    asyncio.run(recover())


@pytest.mark.parametrize("size", [2, 8])
def test_failed_batch_rolls_back_and_blocks_successor_dispatch(tmp_path, size):
    """Cover both a full batch and a partial flush at the next scheduler turn."""
    path = tmp_path / "cell.db"
    resources = [Resource("arm", capacity=2)]
    calls = []

    async def scenario():
        async def record(context, inputs):
            calls.append(context.node_id)

        actions = [Action("record", record, (ResourceClaim("arm"),))]
        graph = Workflow(
            (
                Node("a", "record"),
                Node("b", "record"),
                Node("c", "record", after=("a", "b")),
            )
        )
        with SQLiteJournal(path, result_batch_size=size) as journal:
            async with WorkflowEngine(actions, resources, journal=journal) as engine:
                journal._db.execute(
                    "CREATE TEMP TRIGGER abort_batch BEFORE INSERT ON events "
                    "WHEN NEW.kind='settled' AND NEW.node_id='b' BEGIN "
                    "SELECT RAISE(ABORT, 'batch rejected'); END"
                )
                run = engine.submit(graph, idempotency_key="cycle")
                await run.wait(2)
                assert "batch rejected" in engine.scheduler_snapshot()["journal_error"]
                assert [e["kind"] for e in journal.events(run.run_id)] == [
                    "admitted",
                    "dispatch_intent",
                    "dispatch_intent",
                ]

        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(actions, resources, journal=journal) as engine:
                restored = engine.submit(graph, idempotency_key="cycle")
                assert restored.run_id == run.run_id
                result = await restored.wait(2)
                assert [node.status for node in result.nodes.values()] == [
                    NodeStatus.UNKNOWN,
                    NodeStatus.UNKNOWN,
                    NodeStatus.CANCELLED,
                ]
                assert engine.resource_snapshot()["resources"]["arm"]["used"] == 2
                assert engine.prune_idempotency_keys(0) == 0
                assert calls == ["a", "b"]

    asyncio.run(scenario())


def test_switching_runs_commits_pending_results_before_adapter_entry(tmp_path):
    """The two runs share a dispatch commit but do not share result batches."""
    calls = []

    async def scenario():
        async def record(context, inputs):
            calls.append(context.node_id)

        with SQLiteJournal(tmp_path / "cell.db", result_batch_size=8) as journal:
            async with WorkflowEngine(
                [Action("run", record)], journal=journal
            ) as engine:
                journal._db.execute(
                    "CREATE TEMP TRIGGER abort_result BEFORE INSERT ON events "
                    "WHEN NEW.kind='settled' AND NEW.node_id='first' BEGIN "
                    "SELECT RAISE(ABORT, 'write failed'); END"
                )
                first = engine.submit(
                    Workflow(
                        (Node("first", "run"), Node("next", "run", after=("first",)))
                    )
                )
                other = engine.submit(Workflow((Node("other", "run"),)))
                _, result = await asyncio.gather(first.wait(2), other.wait(2))
                assert calls == ["first"]
                assert result.status == RunStatus.FAILED
                assert "write failed" in result.nodes["other"].error

    asyncio.run(scenario())
