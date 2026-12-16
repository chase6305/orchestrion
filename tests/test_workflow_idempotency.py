"""Submission replay and explicit retention of device execution outcomes."""

import asyncio
import gc
import json
import weakref
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256

import pytest

from orchestrion.workflow import (
    Action,
    ExecutionUncertain,
    FailurePolicy,
    JournalInUse,
    Node,
    OutputRef,
    Resource,
    ResourceClaim,
    RunStatus,
    SQLiteJournal,
    Workflow,
    WorkflowEngine,
    WorkflowRun,
)
from orchestrion.workflow.compiler import submission_fingerprint


async def echo(context, inputs):
    return inputs


def test_one_workflow_snapshot_controls_limits_replay_and_failure_policy():
    fields = {}

    class ConfiguredWorkflow(Workflow):
        def __getattribute__(self, name):
            if name in fields:
                return fields.pop(name)
            return super().__getattribute__(name)

    async def scenario():
        calls = []

        async def record(context, inputs):
            calls.append(context.node_id)
            if context.node_id == "first":
                raise ValueError("rejected")

        nodes = (Node("first", "record"), Node("next", "record"))
        plan = ConfiguredWorkflow(
            nodes + (Node("extra", "record"),), FailurePolicy.CONTINUE_INDEPENDENT
        )
        expected = Workflow(nodes, timeout=5)

        def current():
            fields.update(
                nodes=nodes, failure_policy=FailurePolicy.FAIL_FAST, timeout=5
            )
            return plan

        async with WorkflowEngine(
            [Action("record", record)], max_nodes_per_run=2, max_concurrency=1
        ) as engine:
            assert engine.validate(current()) == engine.validate(expected)
            run = engine.submit(current(), idempotency_key="cycle")
            assert engine.submit(expected, idempotency_key="cycle") is run
            assert run._deadline is not None
            assert (await run.wait(1)).status == RunStatus.FAILED
            assert calls == ["first"]
            with pytest.raises(ValueError, match="max_nodes_per_run"):
                engine.submit(plan)

    asyncio.run(scenario())


@pytest.mark.skipif(
    not hasattr(asyncio, "eager_task_factory"), reason="requires eager task support"
)
def test_key_is_reserved_before_eager_action_start_and_reentrant_replay():
    async def scenario():
        loop = asyncio.get_running_loop()
        original_factory = loop.get_task_factory()
        observed = []

        async def immediate(context, inputs):
            replay = engine.submit(workflow, idempotency_key="cycle")
            observed.append(replay.run_id)
            assert engine.get_run_by_key("cycle") is replay
            assert engine.prune_idempotency_keys(0) == 0

        workflow = Workflow((Node("n", "immediate"),))
        async with WorkflowEngine([Action("immediate", immediate)]) as engine:
            loop.set_task_factory(asyncio.eager_task_factory)
            try:
                run = engine.submit(workflow, idempotency_key="cycle")
                assert (await run.wait(1)).status == RunStatus.SUCCEEDED
                assert observed == [run.run_id]
                assert engine.submit(workflow, idempotency_key="cycle") is run
            finally:
                loop.set_task_factory(original_factory)

    asyncio.run(scenario())


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("hook", ["retire", "future"])
@pytest.mark.parametrize("request_kind", ["same", "different", "another_key"])
def test_reentrant_submission_cannot_overwrite_a_key_or_exceed_retention(
    tmp_path, monkeypatch, durable, hook, request_kind
):
    async def scenario():
        inner, calls = [], []
        graph = Workflow((Node("new", "record"),))

        async def record(context, inputs):
            calls.append(context.run_id)

        def submit_inner():
            inner.append(engine.submit(graph, idempotency_key="occupied"))

        class SubmitOnRelease(str):
            def __del__(self):
                submit_inner()

        storage = SQLiteJournal(tmp_path / "cell.db") if durable else nullcontext()
        with storage as journal:
            async with WorkflowEngine(
                [Action("record", record)],
                max_active_runs=2,
                max_idempotency_keys=1,
                journal=journal,
            ) as engine:
                if hook == "retire":
                    # Cancellation queues both runs for retirement before the
                    # scheduler gets a turn. The next submit releases the inputs.
                    first = Node("old", "record", {"sdk": SubmitOnRelease("input")})
                    old = engine.submit(Workflow((first,)))
                    del first
                    assert old.cancel()
                    assert engine.submit(graph).cancel()
                else:
                    loop = asyncio.get_running_loop()
                    original = loop.create_future

                    def create_future():
                        monkeypatch.setattr(loop, "create_future", original)
                        submit_inner()
                        return original()

                    monkeypatch.setattr(loop, "create_future", create_future)

                if request_kind == "same":
                    replay = engine.submit(graph, idempotency_key="occupied")
                    assert replay is inner[0]
                elif request_kind == "different":
                    changed = Workflow((Node("other", "record"),))
                    with pytest.raises(ValueError, match="different workflow"):
                        engine.submit(changed, idempotency_key="occupied")
                else:
                    with pytest.raises(RuntimeError, match="max_idempotency_keys"):
                        engine.submit(graph, idempotency_key="another")
                assert engine.get_run_by_key("occupied") is inner[0]
                assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 0
                assert (await inner[0].wait(1)).status is RunStatus.SUCCEEDED
                assert calls == [inner[0].run_id]
                assert engine.prune_idempotency_keys(0) == 1

    asyncio.run(scenario())


def test_replay_returns_original_active_and_completed_run_at_admission_limit():
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def move(context, inputs):
            calls.append(context.operation_id)
            entered.set()
            await asyncio.wait_for(release.wait(), 1)
            return {"reached": inputs["target"]}

        workflow = Workflow((Node("move", "move", {"target": [1, 2, 3]}),))
        engine = WorkflowEngine(
            [Action("move", move)], max_active_runs=1, max_idempotency_keys=1
        )
        async with engine:
            try:
                first = engine.submit(workflow, idempotency_key="cycle-42")
                assert engine.submit(workflow, idempotency_key="cycle-42") is first
                await asyncio.wait_for(entered.wait(), 1)
                with pytest.raises(asyncio.TimeoutError):
                    await first.wait(0.001)
                assert engine.submit(workflow, idempotency_key="cycle-42") is first
                with pytest.raises(RuntimeError, match="max_idempotency_keys"):
                    engine.submit(workflow, idempotency_key="cycle-43")
                assert engine.prune_idempotency_keys(0) == 0
                assert first.idempotency_key == "cycle-42"
                with pytest.raises(AttributeError):
                    first.idempotency_key = "changed"
            finally:
                release.set()
            assert (await first.wait(1)).status == RunStatus.SUCCEEDED
            assert engine.submit(workflow, idempotency_key="cycle-42") is first
            assert calls == [first.run_id + "/move"]
            result = first.snapshot()
            result.nodes["move"].output["reached"].clear()
            assert first.snapshot().nodes["move"].output == {"reached": [1, 2, 3]}
        assert engine.get_run_by_key("cycle-42") is first
        assert engine.get_run_by_key("absent") is None
        with pytest.raises(RuntimeError, match="closed"):
            engine.submit(workflow, idempotency_key="cycle-42")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        "inputs",
        "action",
        "priority",
        "node_timeout",
        "claims",
        "dependencies",
        "order",
        "policy",
        "workflow_timeout",
    ],
)
def test_same_key_rejects_changed_execution_snapshot_before_device_io(change):
    async def scenario():
        calls = []

        async def record(context, inputs):
            calls.append(context.node_id)

        nodes = (Node("a", "record", {"target": 1}), Node("b", "record"))
        original = Workflow(nodes)
        node_changes = {
            "inputs": {"inputs": {"target": 2}},
            "action": {"action": "other"},
            "priority": {"priority": 1},
            "node_timeout": {"timeout": 1},
            "claims": {"claims": (ResourceClaim("arm", 2),)},
            "dependencies": {"after": ("b",)},
        }
        changed = original
        if change in node_changes:
            changed = replace(
                original, nodes=(replace(nodes[0], **node_changes[change]), nodes[1])
            )
        elif change == "order":
            changed = replace(original, nodes=tuple(reversed(nodes)))
        elif change == "policy":
            changed = replace(
                original, failure_policy=FailurePolicy.CONTINUE_INDEPENDENT
            )
        elif change == "workflow_timeout":
            changed = replace(original, timeout=1)
        async with WorkflowEngine(
            [Action("record", record), Action("other", record)], [Resource("arm", 2)]
        ) as engine:
            first = engine.submit(original, idempotency_key="cycle")
            with pytest.raises(ValueError, match="different workflow"):
                engine.submit(changed, idempotency_key="cycle")
            assert not calls
            await first.wait(1)
            assert calls == ["a", "b"]

    asyncio.run(scenario())


@pytest.mark.parametrize("first,second", [(True, 1), (1, 1.0), (0.0, -0.0)])
def test_input_fingerprint_preserves_json_scalar_types(first, second):
    async def scenario():
        async with WorkflowEngine([Action("echo", echo)]) as engine:
            run = engine.submit(
                Workflow((Node("n", "echo", {"value": first}),)), idempotency_key="key"
            )
            with pytest.raises(ValueError, match="different workflow"):
                engine.submit(
                    Workflow((Node("n", "echo", {"value": second}),)),
                    idempotency_key="key",
                )
            await run.wait(1)

    asyncio.run(scenario())


def test_literal_preview_marker_cannot_impersonate_an_output_reference():
    async def scenario():
        source = Node("source", "echo", {"pose": [1]})
        bound = Workflow(
            (source, Node("move", "echo", {"x": OutputRef("source", ("pose",))}))
        )
        literal = Workflow(
            (
                source,
                Node(
                    "move",
                    "echo",
                    {"x": {"$output": {"node_id": "source", "path": ["pose"]}}},
                    after=("source",),
                ),
            )
        )
        async with WorkflowEngine([Action("echo", echo)]) as engine:
            assert engine.validate(bound) == engine.validate(literal)
            run = engine.submit(bound, idempotency_key="key")
            with pytest.raises(ValueError, match="different workflow"):
                engine.submit(literal, idempotency_key="key")
            assert (await run.wait(1)).nodes["move"].output == {"x": [1]}

    asyncio.run(scenario())


def test_fingerprint_uses_copied_inputs_and_normalized_claims():
    async def scenario():
        original = Workflow((Node("n", "echo", {"a": [1], "b": 2}),))
        equivalent = Workflow(
            (Node("n", "echo", {"b": 2, "a": [1]}, claims=(ResourceClaim("arm"),)),)
        )
        async with WorkflowEngine(
            [Action("echo", echo, (ResourceClaim("arm"),))], [Resource("arm")]
        ) as engine:
            run = engine.submit(original, idempotency_key="key")
            original.nodes[0].inputs["a"].append(99)
            assert engine.submit(equivalent, idempotency_key="key") is run
            with pytest.raises(ValueError, match="different workflow"):
                engine.submit(original, idempotency_key="key")
            assert (await run.wait(1)).nodes["n"].output == {"a": [1], "b": 2}

    asyncio.run(scenario())


@pytest.mark.parametrize("count", [1, 16, 17, 32, 33])
def test_fingerprint_matches_v1_json_across_node_batches(count):
    engine = WorkflowEngine(
        [Action("echo", echo, (ResourceClaim("arm"),), version="v1")],
        [Resource("arm")],
    )
    nodes, rows = [], []
    for index in range(count):
        previous = str(index - 1)
        ref = OutputRef(previous, ("目标", 0)) if index else None
        nodes.append(
            Node(
                str(index),
                "echo",
                {"目标": [-0.0, True], "from": ref},
                priority=index,
                timeout=2,
                stop_timeout=0.5,
            )
        )
        # The original writer hashed this entire JSON array in a single call.
        source = ["reference", previous, ["目标", 0]] if index else ["value", None]
        target = ["array", [["value", -0.0], ["value", True]]]
        inputs = ["object", [["from", source], ["目标", target]]]
        rows.append(
            [
                str(index),
                "echo",
                "v1",
                inputs,
                [previous] if index else [],
                [["arm", 1]],
                index,
                2,
                0.5,
            ]
        )
    workflow = Workflow(tuple(nodes), timeout=45)
    original = json.dumps(["fail_fast", 45, rows], separators=(",", ":"))
    actual = submission_fingerprint(workflow, engine._compile(workflow))
    assert actual == sha256(original.encode("ascii")).hexdigest()


@pytest.mark.parametrize("width", [128, 129, 256, 257])
def test_fingerprint_preserves_v1_bytes_across_nested_input_batches(width):
    engine = WorkflowEngine([Action("echo", echo)])
    values = {f"值-{i}": i for i in reversed(range(width))}
    fields = [[key, ["value", values[key]]] for key in sorted(values)]
    data = [False] * (width - 1) + [values]
    tagged = [["value", False]] * (width - 1) + [["object", fields]]
    workflow = Workflow((Node("n", "echo", {"rows": data, "end": -0.0}),))
    inputs = ["object", [["end", ["value", -0.0]], ["rows", ["array", tagged]]]]
    row = ["n", "echo", None, inputs, [], [], 0, None, None]
    original = json.dumps(["fail_fast", None, [row]], separators=(",", ":"))
    actual = submission_fingerprint(workflow, engine._compile(workflow))
    assert actual == sha256(original.encode("ascii")).hexdigest()


def test_fingerprint_streaming_preserves_deep_template_nesting():
    engine = WorkflowEngine([Action("echo", echo)])
    data = list(range(129))
    tagged = json.dumps(["array", [["value", i] for i in data]], separators=(",", ":"))
    # One input level becomes three arrays in the v1 encoding.
    depth = 360
    for _ in range(depth):
        data = {"x": data}
    tagged = '["object",[["x",' * depth + tagged + "]]]" * depth
    workflow = Workflow((Node("n", "echo", data),))
    original = '["fail_fast",null,[["n","echo",null,' + tagged + ",[],[],0,null,null]]]"
    actual = submission_fingerprint(workflow, engine._compile(workflow))
    assert actual == sha256(original.encode("ascii")).hexdigest()


@pytest.mark.parametrize("outcome", ["failed", "cancelled", "timed_out"])
def test_terminal_failure_replays_result_without_retry(outcome):
    async def scenario():
        calls = []

        async def work(context, inputs):
            calls.append(context.operation_id)
            if outcome == "failed":
                raise ValueError("device rejected command")
            await context.sleep(1)

        workflow = Workflow(
            (Node("n", "work"),), timeout=0.001 if outcome == "timed_out" else None
        )
        async with WorkflowEngine([Action("work", work)]) as engine:
            run = engine.submit(workflow, idempotency_key="cycle")
            if outcome == "cancelled":
                run.cancel()
            first = await run.wait(1)
            count = len(calls)
            replay = engine.submit(workflow, idempotency_key="cycle")
            assert replay is run
            assert await replay.wait(1) == first
            assert len(calls) == count
            assert first.status == (
                RunStatus.CANCELLED if outcome == "cancelled" else RunStatus.FAILED
            )

    asyncio.run(scenario())


def test_pruning_preserves_active_and_each_unreconciled_operation():
    async def scenario():
        calls = []

        async def lost(context, inputs):
            calls.append(context.operation_id)
            raise ExecutionUncertain("connection lost")

        workflow = Workflow(
            (Node("a", "lost"), Node("b", "lost")), FailurePolicy.CONTINUE_INDEPENDENT
        )
        async with WorkflowEngine([Action("lost", lost)]) as engine:
            run = engine.submit(workflow, idempotency_key="cycle")
            assert engine.prune_idempotency_keys(0) == 0
            assert (await run.wait(1)).status == RunStatus.NEEDS_ATTENTION
            assert engine.prune_idempotency_keys(0) == 0
            assert engine.submit(workflow, idempotency_key="cycle") is run
            engine.confirm_quiescent(run.run_id + "/a", evidence="device a stopped")
            assert engine.prune_idempotency_keys(0) == 0
            engine.confirm_quiescent(run.run_id + "/b", evidence="device b stopped")
            assert engine.submit(workflow, idempotency_key="cycle") is run
            assert engine.prune_idempotency_keys(0) == 1
            assert engine.get_run_by_key("cycle") is None
            assert run.snapshot().status == RunStatus.NEEDS_ATTENTION
            assert len(calls) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
def test_confirmation_during_completion_releases_only_the_original_key(
    tmp_path, monkeypatch, durable, reuse
):
    async def scenario():
        replacements = []
        graph = Workflow((Node("n", "move"),))

        async def move(context, inputs):
            raise ExecutionUncertain("lost reply")

        class ConfirmOnCompletion(asyncio.Future):
            def set_result(self, result):
                super().set_result(result)
                engine.confirm_quiescent(first.operation_id("n"), evidence="idle")
                if reuse:
                    assert engine.prune_idempotency_keys(0) == 1
                    replacements.append(engine.submit(graph, idempotency_key="once"))

        storage = SQLiteJournal(tmp_path / "cell.db") if durable else nullcontext()
        with storage as journal:
            async with WorkflowEngine(
                [Action("move", move)], journal=journal
            ) as engine:
                with monkeypatch.context() as hook:
                    loop = asyncio.get_running_loop()
                    hook.setattr(loop, "create_future", ConfirmOnCompletion)
                    first = engine.submit(graph, idempotency_key="once")
                await first.wait(1)
                retained = first
                if reuse:
                    (retained,) = replacements
                    assert retained is not first
                    await retained.wait(1)
                    keys = engine.scheduler_snapshot()["idempotency_keys"]
                    assert keys["prunable"] == 0
                    assert engine.prune_idempotency_keys(0) == 0
                    engine.confirm_quiescent(
                        retained.operation_id("n"), evidence="idle"
                    )
                assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 1
                assert engine.prune_idempotency_keys(1) == 0
                assert engine.get_run_by_key("once") is retained
                assert engine.prune_idempotency_keys(0) == 1

    asyncio.run(scenario())


def test_pruning_skips_protected_keys_and_stops_before_the_retained_tail(monkeypatch):
    checked = []
    eligible = WorkflowRun._key_prunable.fget

    def inspect(run):
        checked.append(run.idempotency_key)
        return eligible(run)

    async def scenario():
        release = asyncio.Event()

        async def lost(context, inputs):
            raise ExecutionUncertain("lost reply")

        async def hold(context, inputs):
            await asyncio.wait_for(release.wait(), 2)

        actions = [Action("lost", lost), Action("hold", hold), Action("echo", echo)]
        mixed = Workflow(
            (Node("a", "lost"), Node("b", "hold")), FailurePolicy.CONTINUE_INDEPENDENT
        )
        single = Workflow((Node("n", "echo"),))
        async with WorkflowEngine(actions) as engine:
            first = engine.submit(mixed, idempotency_key="first")
            try:
                blocked = engine.submit(
                    Workflow((Node("late", "lost"),)), idempotency_key="blocked"
                )
                assert (await blocked.wait(1)).status is RunStatus.NEEDS_ATTENTION
                for key in ("second", "third", "fourth", "fifth"):
                    await engine.submit(single, idempotency_key=key).wait(1)
                monkeypatch.setattr(WorkflowRun, "_key_prunable", property(inspect))
                assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 4
                assert engine.prune_idempotency_keys(4) == 0
                assert checked == []
                assert engine.prune_idempotency_keys(3) == 1
                assert set(checked).isdisjoint({"third", "fourth", "fifth"})
                assert engine.get_run_by_key("second") is None
                assert engine.get_run_by_key("first") is first
                checked.clear()
                assert engine.prune_idempotency_keys(2) == 1
                # Every remaining queued key is eligible. No per-run checks.
                assert checked == []
                assert engine.get_run_by_key("third") is None
                # A late confirmation makes only this key eligible.
                engine.confirm_quiescent(blocked.operation_id("late"), evidence="idle")
                assert engine.prune_idempotency_keys(2) == 1
                assert checked == []
                assert engine.get_run_by_key("blocked") is None
                engine.confirm_quiescent(first.operation_id("a"), evidence="stopped")
                # An early confirmation must not make an active key eligible.
                assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 2
                assert engine.prune_idempotency_keys(2) == 0
            finally:
                release.set()
            assert (await first.wait(1)).status is RunStatus.NEEDS_ATTENTION
            assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 3
            assert engine.prune_idempotency_keys(2) == 1
            assert engine.get_run_by_key("first") is None
            assert engine.get_run_by_key("fourth") is not None
            assert engine.get_run_by_key("fifth") is not None

    asyncio.run(scenario())


@pytest.mark.parametrize("durable", [False, True])
def test_out_of_order_confirmations_preserve_key_order_without_rescanning(
    tmp_path, monkeypatch, durable
):
    async def lost(context, inputs):
        raise ExecutionUncertain("lost reply")

    async def scenario():
        storage = SQLiteJournal(tmp_path / "cell.db") if durable else nullcontext()
        with storage as journal:
            actions = [Action("lost", lost), Action("echo", echo)]
            async with WorkflowEngine(actions, journal=journal) as engine:
                handles = {}
                for key in "zambyx":
                    action = "lost" if key in "zamb" else "echo"
                    run = engine.submit(
                        Workflow((Node("n", action),)), idempotency_key=key
                    )
                    handles[key] = run
                    await run.wait(1)
                # Skip four protected keys to retire y. Keep x in the queue.
                assert engine.prune_idempotency_keys(1) == 1
                assert engine.get_run_by_key("y") is None
                checked = []
                eligible = WorkflowRun._key_prunable.fget

                def inspect(handle):
                    checked.append(handle.idempotency_key)
                    return eligible(handle)

                monkeypatch.setattr(WorkflowRun, "_key_prunable", property(inspect))
                for key in "bmz":
                    operation = handles[key].operation_id("n")
                    engine.confirm_quiescent(operation, evidence="idle")
                if durable:
                    with journal._transaction(), pytest.raises(JournalInUse):
                        engine.prune_idempotency_keys(1)
                    assert engine.get_run_by_key("z") is handles["z"]
                assert engine.prune_idempotency_keys(3) == 1
                assert engine.get_run_by_key("z") is None
                # The newly released a is older than both m and b.
                engine.confirm_quiescent(handles["a"].operation_id("n"), evidence="idle")
                assert engine.prune_idempotency_keys(2) == 2
                assert engine.get_run_by_key("a") is None
                assert engine.get_run_by_key("m") is None
                assert engine.get_run_by_key("b") is handles["b"]
                assert engine.get_run_by_key("x") is handles["x"]
                assert engine.prune_idempotency_keys(0) == 2
                assert set(checked).isdisjoint("zamb")
                if durable:
                    assert journal._load() == []

    asyncio.run(scenario())


def test_explicit_pruning_releases_capacity_and_allows_intentional_key_reuse():
    async def scenario():
        calls = []

        async def record(context, inputs):
            calls.append(context.operation_id)
            return inputs

        workflow = Workflow((Node("n", "record"),))
        async with WorkflowEngine(
            [Action("record", record)], max_idempotency_keys=2
        ) as engine:
            first = engine.submit(workflow, idempotency_key="first")
            await first.wait(1)
            second = engine.submit(workflow, idempotency_key="second")
            await second.wait(1)
            with pytest.raises(RuntimeError, match="max_idempotency_keys"):
                engine.submit(workflow, idempotency_key="third")
            assert engine.prune_idempotency_keys() == 0
            assert engine.prune_idempotency_keys(keep_last=2) == 0
            assert engine.get_run_by_key("first") is first
            assert engine.get_run_by_key("second") is second
            assert engine.prune_idempotency_keys(keep_last=1) == 1
            assert engine.get_run_by_key("first") is None
            assert engine.get_run_by_key("second") is second
            assert (await first.wait(1)).status == RunStatus.SUCCEEDED
            replacement = engine.submit(workflow, idempotency_key="first")
            assert replacement is not first
            await replacement.wait(1)
            assert len(calls) == 3
            assert len(set(calls)) == 3

    asyncio.run(scenario())


def test_failed_driver_start_removes_a_key_skipped_during_its_factory():
    async def scenario():
        loop = asyncio.get_running_loop()
        original = loop.get_task_factory()
        graph = Workflow((Node("n", "echo"),))

        def factory(loop, coroutine, **kwargs):
            if coroutine.cr_code.co_name == "_schedule":
                cancelled = engine.submit(graph, idempotency_key="cancelled")
                assert cancelled.cancel()
                # At capacity, admission retires the cancelled follow-up.
                engine.submit(graph, idempotency_key="pending")
                assert cancelled.done
                assert engine.prune_idempotency_keys(0) == 1
                raise RuntimeError("cannot start driver")
            return asyncio.Task(coroutine, loop=loop, **kwargs)

        async with WorkflowEngine([Action("echo", echo)], max_active_runs=2) as engine:
            loop.set_task_factory(factory)
            try:
                with pytest.raises(RuntimeError, match="cannot start driver"):
                    engine.submit(graph, idempotency_key="rejected")
            finally:
                loop.set_task_factory(original)
            assert engine.get_run_by_key("rejected") is None
            assert engine.get_run_by_key("cancelled") is None
            assert engine.get_run_by_key("pending").done
            assert engine.prune_idempotency_keys(0) == 1
            assert engine.get_run_by_key("pending") is None

    asyncio.run(scenario())


def test_failed_submission_does_not_reserve_a_key_or_exhaust_retention():
    async def scenario():
        engine = WorkflowEngine([Action("echo", echo)], max_idempotency_keys=1)
        loop = asyncio.get_running_loop()
        factory = loop.get_task_factory()

        def reject_driver(loop, coroutine, **kwargs):
            if coroutine.cr_code.co_name == "_schedule":
                raise RuntimeError("cannot start scheduler")
            return asyncio.Task(coroutine, loop=loop, **kwargs)

        async with engine:
            with pytest.raises(ValueError, match="unknown action"):
                engine.submit(Workflow((Node("n", "missing"),)), idempotency_key="key")
            assert engine.get_run_by_key("key") is None
            loop.set_task_factory(reject_driver)
            try:
                with pytest.raises(RuntimeError, match="cannot start scheduler"):
                    engine.submit(Workflow((Node("n", "echo"),)), idempotency_key="key")
            finally:
                loop.set_task_factory(factory)
            assert engine.get_run_by_key("key") is None
            assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 0
            run = engine.submit(Workflow((Node("n", "echo"),)), idempotency_key="key")
            await run.wait(1)
            assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_failed_driver_start_settles_work_accepted_by_its_factory(
    tmp_path, durable, failure
):
    async def scenario():
        loop = asyncio.get_running_loop()
        original = loop.get_task_factory()
        graph = Workflow((Node("n", "record"),))
        accepted, calls = [], []

        async def record(context, inputs):
            calls.append(context.operation_id)

        def factory(loop, coroutine, **kwargs):
            if coroutine.cr_code.co_name == "_schedule":
                accepted.append(engine.submit(graph, idempotency_key="followup"))
                raise failure("cannot start driver")
            return asyncio.Task(coroutine, loop=loop, **kwargs)

        path = tmp_path / "cell.db"
        storage = SQLiteJournal(path) if durable else nullcontext()
        with storage as journal:
            engine = WorkflowEngine([Action("record", record)], journal=journal)
            try:
                loop.set_task_factory(factory)
                with pytest.raises(failure, match="cannot start driver"):
                    engine.submit(graph, idempotency_key="rejected")
            finally:
                loop.set_task_factory(original)
                await engine.aclose(1)
            (followup,) = accepted
            assert (await followup.wait(1)).status is RunStatus.FAILED
            assert engine.get_run_by_key("rejected") is None
            assert engine.get_run_by_key("followup") is followup
            assert engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == 1
            assert engine.scheduler_snapshot()["scheduler_error"]
        if durable:
            with SQLiteJournal(path) as journal:
                async with WorkflowEngine(
                    [Action("record", record)], journal=journal
                ) as restored:
                    assert restored.get_run_by_key("rejected") is None
                    replay = restored.submit(graph, idempotency_key="followup")
                    assert replay.run_id == followup.run_id
                    assert (await replay.wait(1)).status is RunStatus.FAILED
        assert not calls

    asyncio.run(scenario())


@pytest.mark.parametrize("failure_at", [1, 2, "second_claim"])
def test_ready_queue_preparation_failure_releases_admission_and_allows_key_reuse(
    failure_at, monkeypatch
):
    async def scenario():
        calls = []

        async def record(context, inputs):
            calls.append(context.node_id)

        workflow = Workflow(
            (
                Node("first", "record"),
                Node("second", "record"),
                Node("dependent", "record", after=("second",)),
            )
        )
        claims = (ResourceClaim("arm"), ResourceClaim("tool"))
        engine = WorkflowEngine(
            [Action("record", record, claims)], [Resource("arm"), Resource("tool")]
        )
        attempts = []
        prepare = engine._make_ready
        tool_queue = engine._resource_waiters["tool"]
        queue_type = type(tool_queue)
        push = queue_type.push

        def fail_preparation(run, item):
            prepare(run, item)
            attempts.append(item.node_id)
            if len(attempts) == failure_at:
                raise RuntimeError("ready queue preparation failed")

        def fail_claim_insertion(queue, entry):
            if queue is tool_queue:
                raise RuntimeError("ready queue preparation failed")
            push(queue, entry)

        try:
            with monkeypatch.context() as failure:
                if failure_at == "second_claim":
                    failure.setattr(queue_type, "push", fail_claim_insertion)
                else:
                    failure.setattr(engine, "_make_ready", fail_preparation)
                with pytest.raises(
                    RuntimeError, match="ready queue preparation failed"
                ):
                    engine.submit(workflow, idempotency_key="retry")
            assert calls == []
            assert engine.get_run_by_key("retry") is None
            snapshot = engine.scheduler_snapshot()
            assert snapshot["active_runs"] == 0
            assert snapshot["running_actions"] == 0
            assert snapshot["idempotency_keys"]["prunable"] == 0
            for resource in snapshot["resources"].values():
                assert resource["waiting"] == 0
                assert resource["next_operation"] is None
                assert resource["used"] == 0
            retry = engine.submit(workflow, idempotency_key="retry")
            assert (await retry.wait(1)).status is RunStatus.SUCCEEDED
            assert calls == ["first", "second", "dependent"]
        finally:
            await engine.aclose(1)

    asyncio.run(scenario())


def test_unkeyed_submissions_are_not_deduplicated_or_retained():
    async def scenario():
        engine = WorkflowEngine([Action("echo", echo)], max_idempotency_keys=1)
        workflow = Workflow((Node("n", "echo"),))
        async with engine:
            retained = engine.submit(workflow, idempotency_key="key")
            first = engine.submit(workflow)
            second = engine.submit(workflow)
            assert first is not second
            assert first.idempotency_key is None
            await asyncio.gather(retained.wait(1), first.wait(1), second.wait(1))
            reference = weakref.ref(first)
            del first
            # Let worker and driver completion callbacks relinquish their handles.
            await asyncio.sleep(0)
            gc.collect()
            assert reference() is None
            assert engine.get_run_by_key("key") is retained

    asyncio.run(scenario())


@pytest.mark.parametrize("key", ["", 1, False, [], {}])
def test_invalid_idempotency_keys_are_rejected(key):
    async def scenario():
        async with WorkflowEngine([Action("echo", echo)]) as engine:
            with pytest.raises((TypeError, ValueError)):
                engine.submit(Workflow((Node("n", "echo"),)), idempotency_key=key)
            with pytest.raises((TypeError, ValueError)):
                engine.get_run_by_key(key)

    asyncio.run(scenario())


@pytest.mark.parametrize("value", [-1, True, 1.5, None])
def test_invalid_retention_limits_are_rejected(value):
    with pytest.raises((TypeError, ValueError)):
        WorkflowEngine([], max_idempotency_keys=value)

    async def scenario():
        async with WorkflowEngine([]) as engine:
            with pytest.raises(ValueError):
                engine.prune_idempotency_keys(value)

    asyncio.run(scenario())
