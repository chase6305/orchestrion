"""An idle scheduler must not retain a completed run's last dispatched inputs."""

import asyncio
import gc
import weakref
from contextlib import nullcontext

import pytest

from orchestrion.workflow import (
    Action,
    ActionOutcome,
    FailurePolicy,
    JournalError,
    Node,
    Resource,
    ResourceClaim,
    RunStatus,
    SQLiteJournal,
    Workflow,
    WorkflowEngine,
)


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("confirm_first", [False, True])
def test_pruned_handle_cleanup_can_reuse_another_key_in_the_batch(
    tmp_path, durable, confirm_first
):
    async def scenario():
        calls, removed, replacements, errors = [], [], [], []

        async def record(context, inputs):
            calls.append(context.operation_id)
            if context.node_id == "lost":
                return ActionOutcome.unknown("lost reply")

        def on_release(_):
            try:
                removed.append(engine.prune_idempotency_keys(0))
                replacements.append(engine.submit(graph, idempotency_key="b"))
            except Exception as exc:
                errors.append(exc)

        graph = Workflow((Node("write", "record"),))
        lost = Workflow((Node("lost", "record"),))
        keys = ("a", "skip", "b", "c") if confirm_first else ("a", "b", "c")
        path = tmp_path / "cell.db"
        actions = [Action("record", record)]
        with SQLiteJournal(path) if durable else nullcontext() as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                for key in keys:
                    plan = lost if key == "a" and confirm_first else graph
                    run = engine.submit(plan, idempotency_key=key)
                    if key == "a":
                        first = weakref.ref(run, on_release)
                    await run.wait(1)
                # Release worker references before dropping the retained keys.
                await asyncio.sleep(0)
                if confirm_first:
                    # Skip protected "a", then retire it together with "b".
                    assert engine.prune_idempotency_keys(2) == 1
                    engine.confirm_quiescent(
                        first().operation_id("lost"), evidence="idle"
                    )
                assert engine.prune_idempotency_keys(1) == 2
                gc.collect()
                assert first() is None
                assert not errors
                assert removed == [1]
                (replacement,) = replacements
                assert engine.submit(graph, idempotency_key="b") is replacement
                assert (await replacement.wait(1)).status is RunStatus.SUCCEEDED
                assert len(calls) == len(set(calls)) == len(keys) + 1
        if durable:
            with SQLiteJournal(path) as journal:
                async with WorkflowEngine(actions, journal=journal) as engine:
                    replay = engine.submit(graph, idempotency_key="b")
                    assert replay.run_id == replacement.run_id
                    assert replay.done
                    assert len(calls) == len(keys) + 1

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["durable", "keyed", "memory", "write_failed"])
def test_pending_confirmations_keep_leases_after_a_durable_handle_is_dropped(
    tmp_path, mode
):
    async def lost(context, inputs):
        context.checkpoint({"ticket": context.operation_id})
        return ActionOutcome.unknown("lost contact")

    async def scenario():
        storage = nullcontext() if mode == "memory" else SQLiteJournal(tmp_path / "db")
        with storage as journal:
            async with WorkflowEngine(
                [Action("lost", lost, (ResourceClaim("arm"),))],
                [Resource("arm", 2)],
                journal=journal,
            ) as engine:
                if mode == "write_failed":
                    journal._db.execute(
                        "CREATE TEMP TRIGGER reject_result BEFORE INSERT ON events "
                        "WHEN NEW.kind='settled' BEGIN SELECT RAISE(ABORT, 'lost'); END"
                    )
                graph = Workflow(
                    (Node("a", "lost"), Node("b", "lost")),
                    failure_policy=FailurePolicy.CONTINUE_INDEPENDENT,
                )
                key = "keep" if mode == "keyed" else None
                run = engine.submit(graph, idempotency_key=key)
                assert (await run.wait(2)).status is RunStatus.NEEDS_ATTENTION
                if mode != "write_failed":
                    engine.confirm_quiescent(run.operation_id("b"), evidence="idle")
                    assert run.events()[-1].kind == "reconciled"
                rid, operation = run.run_id, run.operation_id("a")
                reference = weakref.ref(run)
                del run
                await asyncio.sleep(0)
                gc.collect()
                assert (reference() is None) == (mode == "durable")
                assert engine.resource_snapshot()["resources"]["arm"]["used"] == 1
                if mode == "write_failed":
                    with pytest.raises(JournalError):
                        engine.confirm_quiescent(operation, evidence="idle")
                    assert operation in engine.resource_snapshot()["quarantined"]
                    return
                if journal is not None:
                    node = journal.get_run(rid)["nodes"][0]
                    assert node["checkpoint"] == {"ticket": operation}
                    assert journal.prune_completed_runs(0) == 0
                engine.confirm_quiescent(operation, evidence="idle")
                assert not engine.resource_snapshot()["quarantined"]
                if journal is not None:
                    assert journal.events(rid)[-1]["node_id"] == "a"
                    assert not journal._event_counts

    asyncio.run(scenario())


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("idempotency_key", [None, "retained"])
def test_scheduler_releases_completed_run_while_another_run_is_active(
    fails, idempotency_key
):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold(context, inputs):
            entered.set()
            await asyncio.wait_for(release.wait(), 2)

        async def finish(context, inputs):
            if fails:
                raise ValueError("device failed")
            return None

        async with WorkflowEngine(
            [Action("hold", hold), Action("finish", finish)]
        ) as engine:
            long_run = engine.submit(Workflow((Node("hold", "hold"),)))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                short_run = engine.submit(
                    Workflow((Node("done", "finish", {"payload": "x" * 100000}),)),
                    idempotency_key=idempotency_key,
                )
                run_ref = weakref.ref(short_run)
                input_ref = weakref.ref(short_run._by_id["done"])
                expected = RunStatus.FAILED if fails else RunStatus.SUCCEEDED
                assert (await short_run.wait(1)).status is expected
                del short_run
                # Let worker completion callbacks drain before checking retention.
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                gc.collect()
                assert input_ref() is None
                assert (run_ref() is None) == (idempotency_key is None)
                assert not long_run.done
            finally:
                release.set()
                await long_run.wait(1)

    asyncio.run(scenario())


@pytest.mark.parametrize("shared_resource", [False, True])
def test_cancelling_behind_the_queue_head_releases_runs_and_bounds_heap_growth(
    shared_resource,
):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def hold(context, inputs):
            entered.set()
            await asyncio.wait_for(release.wait(), 3)

        async def record(context, inputs):
            calls.append(context.node_id)

        claims = (ResourceClaim("arm"),) if shared_resource else ()
        async with WorkflowEngine(
            [Action("hold", hold, claims), Action("record", record, claims)],
            [Resource("arm")],
            max_concurrency=1,
        ) as engine:
            owner = engine.submit(Workflow((Node("owner", "hold"),)))
            try:
                await asyncio.wait_for(entered.wait(), 1)
                keep = engine.submit(
                    Workflow((
                        Node("first", "record", priority=2),
                        Node("second", "record", priority=2),
                        Node("last", "record"),
                    ))
                )
                workflow = Workflow((Node("discard", "record", priority=-1),))
                references = []
                for _ in range(100):
                    discarded = engine.submit(workflow)
                    references.append(weakref.ref(discarded))
                    assert discarded.cancel()
                assert (await discarded.wait(1)).status is RunStatus.CANCELLED
                del discarded
                gc.collect()
                assert all(reference() is None for reference in references)
                assert not calls
                queue = (
                    engine._resource_waiters["arm"]
                    if shared_resource else engine._ready_heap
                )
                assert len(queue) == 3
                assert len(queue._heap) <= len(queue) + max(len(queue) // 2, 32)
            finally:
                release.set()
            assert (await keep.wait(1)).status is RunStatus.SUCCEEDED
            await owner.wait(1)
            assert calls == ["first", "second", "last"]

    asyncio.run(scenario())


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("event_limit", [2, 3], ids=["ready", "running"])
def test_feedback_finalizer_cancelling_during_dispatch_does_not_leave_a_waiter(
    eager, event_limit
):
    if eager and not hasattr(asyncio, "eager_task_factory"):
        pytest.skip("requires eager task support")

    async def scenario():
        loop = asyncio.get_running_loop()
        original_factory = loop.get_task_factory()
        entered, release = asyncio.Event(), asyncio.Event()
        cancellations, calls = [], []

        class CancelOnRelease(str):
            def __del__(self):
                cancellations.append(engine.get_run_by_key("retire").cancel())

        async def hold(context, inputs):
            entered.set()
            await asyncio.wait_for(release.wait(), 3)

        async def report(context, inputs):
            context.report(CancelOnRelease("cancel when evicted"))

        async def record(context, inputs):
            calls.append(context.node_id)

        engine = WorkflowEngine(
            [
                Action("hold", hold),
                Action("report", report),
                Action("record", record, (ResourceClaim("arm"),)),
            ],
            [Resource("arm")],
            max_events_per_run=event_limit,
        )
        try:
            if eager:
                loop.set_task_factory(asyncio.eager_task_factory)
            owner = engine.submit(Workflow((Node("owner", "hold"),)))
            await asyncio.wait_for(entered.wait(), 1)
            run = engine.submit(
                Workflow((
                    Node("report", "report"),
                    Node("retired", "record", after=("report",)),
                )),
                idempotency_key="retire",
            )
            assert (await run.wait(1)).status is RunStatus.CANCELLED
            assert cancellations == [True]
            assert not calls
            snapshot = engine.scheduler_snapshot()
            assert snapshot["resources"]["arm"]["waiting"] == 0
            assert snapshot["scheduler_error"] is None
            follow = engine.submit(Workflow((Node("follow", "record"),)))
            assert (await follow.wait(1)).status is RunStatus.SUCCEEDED
            assert calls == ["follow"]
            assert not owner.done
        finally:
            release.set()
            loop.set_task_factory(original_factory)
            await engine.aclose(2)

    asyncio.run(scenario())


def test_background_child_context_does_not_retain_a_completed_engine():
    async def scenario():
        release = asyncio.Event()
        background = []

        async def observer():
            await release.wait()

        async def work(context, inputs):
            background.append(asyncio.create_task(observer()))

        try:
            engine = WorkflowEngine([Action("work", work)])
            reference = weakref.ref(engine)
            async with engine:
                run = engine.submit(Workflow((Node("n", "work"),)))
                await run.wait(1)
            del run, engine
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            gc.collect()
            assert reference() is None
            assert not background[0].done()
        finally:
            release.set()
            await asyncio.gather(*background)

    asyncio.run(scenario())
