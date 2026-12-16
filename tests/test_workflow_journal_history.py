"""Bounded audit history, retained handles and durable submission identity."""

import asyncio
import json
import sqlite3
from collections import UserString
from contextlib import closing
from unittest.mock import patch

import pytest

import orchestrion.workflow.journal as journal_module
import orchestrion.workflow.recovery as recovery_module
from orchestrion.workflow import (
    Action,
    ExecutionUncertain,
    FailurePolicy,
    JournalError,
    Node,
    NodeStatus,
    OutputRef,
    Resource,
    ResourceClaim,
    RunStatus,
    SQLiteJournal,
    Workflow,
    WorkflowEngine,
    WorkflowEvent,
)


async def echo(context, inputs):
    return inputs


def test_policy_and_journal_mode_use_the_underlying_text(tmp_path):
    class Setting(str):
        def __hash__(self):
            raise AssertionError("custom hash used to select a policy")

        def __eq__(self, other):
            raise AssertionError("custom comparison used to select a policy")

    workflow = Workflow((Node("n", "echo"),), failure_policy=Setting("fail_fast"))
    assert workflow.failure_policy is FailurePolicy.FAIL_FAST
    with SQLiteJournal(tmp_path / "cell.db", journal_mode=Setting("delete")) as journal:
        assert journal.journal_mode == "delete"
        assert journal.synchronous == 3


def test_json_aliases_cannot_overwrite_a_field_or_hide_a_claim():
    pair, symbol = "\ud83d\udcf7", "\U0001f4f7"
    assert ResourceClaim(pair).resource == Resource(symbol).name
    assert OutputRef("read", (pair,)).path == (symbol,)
    assert Node("read", "echo", {pair: 1}).inputs == {symbol: 1}
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        Node("read", "echo", {pair: 1, symbol: 2})
    with pytest.raises(ValueError, match="duplicate resource"):
        WorkflowEngine([], [Resource(pair), Resource(symbol)])


def test_json_text_matches_live_commands_checkpoints_and_keyed_replay(tmp_path):
    pair, symbol = "\ud83d\udcf7", "\U0001f4f7"
    calls = []

    async def capture(context, inputs):
        calls.append(inputs)
        context.checkpoint({"text": [pair, "\ud800"]})
        return pair

    async def scenario():
        for text in (pair, symbol):
            with SQLiteJournal(tmp_path / "cell.db") as journal:
                async with WorkflowEngine(
                    [Action("capture", capture)], journal=journal
                ) as engine:
                    graph = Workflow((Node("n", "capture", {"text": text}),))
                    run = engine.submit(graph, idempotency_key="once")
                    result = (await run.wait(1)).nodes["n"]
                    stored = journal.get_run(run.run_id)["nodes"][0]
                    assert result.output == stored["output"] == symbol
                    assert result.checkpoint == stored["checkpoint"] == {
                        "text": [symbol, "\ud800"]
                    }
        assert calls == [{"text": symbol}]

    asyncio.run(scenario())


@pytest.mark.parametrize("field", ["node", "action", "version", "key"])
def test_invalid_sqlite_text_does_not_close_admission(tmp_path, field):
    invalid = "name-\udcff"
    action = invalid if field == "action" else "other"
    node_id = invalid if field == "node" else "n"
    key = invalid if field == "key" else "once"
    actions = [
        Action("echo", echo),
        Action(action, echo, version=invalid if field == "version" else None),
    ]

    async def scenario():
        with SQLiteJournal(tmp_path / "cell.db") as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                bad = Workflow((Node(node_id, action),))
                if field != "key":
                    with pytest.raises(ValueError, match="UTF-8"):
                        engine.validate(bad)
                with pytest.raises(ValueError, match="UTF-8"):
                    engine.submit(bad, idempotency_key=key)
                assert journal._load() == []
                assert engine.scheduler_snapshot()["journal_error"] is None
                good = Workflow((Node("n", "echo"),))
                run = engine.submit(good, idempotency_key="once")
                assert (await run.wait(1)).status is RunStatus.SUCCEEDED

    asyncio.run(scenario())


def test_sqlite_escapes_diagnostics_but_requires_exact_evidence(tmp_path):
    path = tmp_path / "cell.db"
    resources = [Resource("arm", 2)]

    async def report(context, inputs):
        if context.node_id == "failed":
            raise FileNotFoundError("文件-\udcff")
        raise ExecutionUncertain("设备-\udcff")

    async def scenario():
        action = Action("report", report, (ResourceClaim("arm"),))
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine([action], resources, journal=journal) as engine:
                run = engine.submit(
                    Workflow(
                        (Node("failed", "report"), Node("lost", "report")),
                        failure_policy=FailurePolicy.CONTINUE_INDEPENDENT,
                    ),
                    idempotency_key="once",
                )
                result = await run.wait(1)
                assert result.nodes["failed"].status is NodeStatus.FAILED
                assert result.nodes["failed"].error.endswith("文件-\\udcff")
                assert result.nodes["lost"].status is NodeStatus.UNKNOWN
                assert result.nodes["lost"].error.endswith("设备-\\udcff")
                assert engine.scheduler_snapshot()["journal_error"] is None
                operation = run.operation_id("lost")
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine([], resources, journal=journal) as engine:
                assert engine.get_run_by_key("once").snapshot() == result
                with pytest.raises(ValueError, match="UTF-8"):
                    engine.confirm_quiescent(operation, evidence="idle-\udcff")
                assert engine.resource_snapshot()["resources"]["arm"]["used"] == 1
                engine.confirm_quiescent(operation, evidence="已停止")
                assert engine.resource_snapshot()["resources"]["arm"]["used"] == 0

    asyncio.run(scenario())


def test_output_paths_and_fields_match_the_durable_submission(tmp_path):
    class Field(str):
        def __hash__(self):
            return hash((type(self), str.__str__(self)))

        def __eq__(self, other):
            return type(self) is type(other) and str.__eq__(self, other)

    class Index(int):
        def __lt__(self, other):
            return False

    with pytest.raises(ValueError, match="nonnegative"):
        OutputRef("read", (Index(-1),))
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        Node("read", "echo", {"data": {Field("x"): 1, "x": 2}})

    def graph(key, index):
        return Workflow(
            (
                Node("read", "echo", {key: [42]}),
                Node("use", "echo", {"value": OutputRef("read", ("x", index))}),
                Node("again", "echo", {"value": OutputRef("read", (key, 0))}),
            )
        )

    async def scenario():
        path = tmp_path / "cell.db"
        actions = [Action("echo", echo)]
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                run = engine.submit(graph(Field("x"), Index(0)), idempotency_key="once")
                result = await run.wait(2)
                assert result.status is RunStatus.SUCCEEDED
                assert result.nodes["read"].output == {"x": [42]}
                for name in ("use", "again"):
                    assert result.nodes[name].output == {"value": 42}
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                replay = engine.submit(graph("x", 0), idempotency_key="once")
                assert await replay.wait(2) == result

    asyncio.run(scenario())


def test_recovered_operations_with_equal_claims_release_units_independently(tmp_path):
    path = tmp_path / "cell.db"
    resources = [Resource("arm", 5)]
    pair = (ResourceClaim("arm", 2),)
    graph = Workflow(
        (
            Node("done", "move", claims=pair),
            Node("a", "move", claims=pair),
            Node("b", "move", claims=pair),
            Node("c", "move", claims=(ResourceClaim("arm"),)),
            Node("d", "move"),
        ),
        failure_policy=FailurePolicy.CONTINUE_INDEPENDENT,
    )

    async def move(context, inputs):
        context.checkpoint({"ticket": context.node_id})
        if context.node_id != "done":
            raise ExecutionUncertain("lost result")

    async def scenario():
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [Action("move", move, version="v1")], resources, journal=journal
            ) as engine:
                run = engine.submit(graph, idempotency_key="once")
                expected = await run.wait(2)
                nodes = journal.get_run(run.run_id)["nodes"]
                nodes[0]["claims"].clear()
                assert nodes[1]["claims"] == {"arm": 2}
                nodes[1]["claims"].clear()
                assert nodes[2]["claims"] == {"arm": 2}

        with SQLiteJournal(path) as journal:
            async with WorkflowEngine([], resources, journal=journal) as engine:
                restored = engine.get_run_by_key("once")
                assert restored.snapshot() == expected
                a, b = (restored.operation_id(name) for name in ("a", "b"))
                assert engine._leases[a] is engine._leases[b]
                for name, used in (("b", 5), ("c", 3), ("a", 2), ("d", 0)):
                    arm = engine.resource_snapshot()["resources"]["arm"]
                    assert arm["used"] == used
                    assert engine.prune_idempotency_keys(0) == 0
                    operation = restored.operation_id(name)
                    engine.confirm_quiescent(operation, evidence="idle")
                assert engine.prune_idempotency_keys(0) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("output", "{"),
        ("checkpoint", '{"id":1,"id":2}'),
        ("claims", "[]"),
        ("output", '{"samples":[-Infinity]}'),
        ("checkpoint", "[1e9999]"),
        ("claims", '{"arm":NaN}'),
    ],
)
def test_recovery_checks_unretained_data_before_changing_interrupted_work(
    tmp_path, field, invalid
):
    async def recover(journal):
        async with WorkflowEngine([], journal=journal):
            pytest.fail("accepted an invalid durable operation")

    with SQLiteJournal(tmp_path / "cell.db") as journal:
        with journal._transaction() as db:
            db.execute(
                "INSERT INTO runs VALUES ('old', NULL, NULL, 'running', 1, 2, NULL)"
            )
            db.execute(
                "INSERT INTO nodes(run_id,node_id,action,status,claims) VALUES "
                "('old','a','read','succeeded','{}'), ('old','b','read','pending','{}')"
            )
            db.execute(f"UPDATE nodes SET {field}=? WHERE node_id='a'", (invalid,))
        before = list(db.iterdump())
        with pytest.raises(JournalError):
            journal.get_run("old")
        with pytest.raises(JournalError):
            asyncio.run(recover(journal))
        assert list(db.iterdump()) == before


def test_audit_details_reject_nonfinite_numbers_and_keep_valid_json(tmp_path):
    with SQLiteJournal(tmp_path / "cell.db") as journal:
        with journal._transaction() as db:
            db.execute(
                "INSERT INTO runs VALUES ('old', NULL, NULL, 'running', 1, 1, NULL)"
            )
            db.execute(
                "INSERT INTO events(run_id,kind,timestamp,detail) "
                "VALUES ('old','checkpoint',1,'[Infinity]')"
            )
        with pytest.raises(JournalError, match="nonfinite JSON number"):
            journal.events("old")
        valid = '["Infinity","NaN",-0.0,5e-324,1.7976931348623157e+308]'
        with journal._transaction() as db:
            db.execute("UPDATE events SET detail=?", (valid,))
        detail = journal.events("old")[0]["detail"]
        assert json.dumps(detail, separators=(",", ":"), allow_nan=False) == valid


@pytest.mark.parametrize("depth", [650, 2048])
def test_deep_journal_data_can_be_copied_if_the_decoder_accepts_it(tmp_path, depth):
    # An earlier writer may have had more stack space. In particular, list
    # comprehensions consume an extra frame per level before Python 3.12.
    payload = "[" * depth + '{"sample":[42]}' + "]" * depth

    def leaf(value):
        for _ in range(depth):
            value = value[0]
        return value["sample"]

    async def recover(journal):
        async with WorkflowEngine([], journal=journal) as engine:
            run = engine.get_run_by_key("sensor")
            first = (await run.wait(1)).nodes["read"]
            leaf(first.output).clear()
            assert leaf(first.checkpoint) == [42]
            leaf(first.checkpoint).clear()
            again = run.snapshot().nodes["read"]
            assert leaf(again.output) == leaf(again.checkpoint) == [42]

    with SQLiteJournal(tmp_path / "cell.db") as journal:
        with journal._transaction() as db:
            db.execute(
                "INSERT INTO runs VALUES ('old','sensor','v1','succeeded',1,1,2)"
            )
            db.execute(
                "INSERT INTO nodes(run_id,node_id,action,status,claims,output,checkpoint) "
                "VALUES ('old','read','sample','succeeded','{}',?,?)",
                (payload, payload),
            )
        try:
            json.loads(payload)
        except RecursionError:
            with pytest.raises(JournalError, match="decoder nesting"):
                asyncio.run(recover(journal))
        else:
            asyncio.run(recover(journal))


def test_interrupted_queue_recovers_in_groups_without_losing_a_late_lease(tmp_path):
    path = tmp_path / "cell.db"
    resources = [Resource("arm")]
    calls = []

    async def record(context, inputs):
        calls.append(context.node_id)
        context.checkpoint({"ticket": "one"})

    async def scenario():
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [Action("work", record, (ResourceClaim("arm"),))],
                resources,
                max_concurrency=1,
                journal=journal,
            ) as engine:
                # Leave one intent after an unstarted node in insertion order.
                with patch.object(journal, "_settle", side_effect=JournalError("stop")):
                    nodes = (Node("later", "work"), Node("first", "work", priority=2))
                    active = engine.submit(Workflow(nodes))
                    queued = engine.submit(
                        Workflow(tuple(Node(str(i), "work") for i in range(32)))
                    )
                    keyed = engine.submit(
                        Workflow((Node("retained", "work"),)), idempotency_key="keep"
                    )
                    await asyncio.gather(*(r.wait(2) for r in (active, queued, keyed)))
                assert calls == ["first"]

        with SQLiteJournal(path) as journal:
            statements = []
            journal._db.set_trace_callback(statements.append)
            engine = WorkflowEngine([], resources, journal=journal)
            with patch.object(
                recovery_module, "NodeResult", wraps=recovery_module.NodeResult
            ) as build:
                async with engine:
                    journal._db.set_trace_callback(None)
                    # Only the keyed node needs a retained result object.
                    assert build.call_count == 1
                    updates = [s for s in statements if s.startswith("UPDATE nodes SET")]
                    # Two states in the active graph, one each in the two queues.
                    assert len(updates) == 4
                    operation = active.operation_id("first")
                    assert operation in engine.resource_snapshot()["quarantined"]
                    active_nodes = journal.get_run(active.run_id)["nodes"]
                    assert [n["status"] for n in active_nodes] == ["cancelled", "unknown"]
                    assert active_nodes[1]["checkpoint"] == {"ticket": "one"}
                    result = await engine.get_run_by_key("keep").wait(1)
                    assert result.nodes["retained"].status == NodeStatus.CANCELLED
                    nodes = journal.get_run(queued.run_id)["nodes"]
                    assert len(nodes) == 32
                    assert all(n["status"] == "cancelled" for n in nodes)
                    nodes[0]["claims"].clear()
                    assert nodes[1]["claims"] == {"arm": 1}
                    assert journal.prune_completed_runs(0) == 1
                    engine.confirm_quiescent(operation, evidence="controller stopped")
                    assert journal.prune_completed_runs(0) == 1

    asyncio.run(scenario())


def test_admission_reuses_action_claims_without_losing_node_overrides(tmp_path):
    async def scenario():
        actions = [
            Action("move", echo, (ResourceClaim("arm"),)),
            Action("read", echo),
        ]
        workflow = Workflow(
            (
                Node("a", "move"),
                Node("b", "move"),
                Node("c", "move", claims=(ResourceClaim("arm", 2),)),
                Node("d", "read"),
                Node("e", "move"),
            )
        )
        with SQLiteJournal(tmp_path / "cell.db") as journal:
            async with WorkflowEngine(
                actions, [Resource("arm", 2)], journal=journal
            ) as engine:
                with patch.object(
                    journal_module, "_json", wraps=journal_module._json
                ) as encode:
                    run = engine.submit(workflow)
                encoded = [call.args[0] for call in encode.call_args_list]
                assert 0 < encoded.count({"arm": 1}) <= 2
                assert run.cancel()
                await run.wait(2)
                nodes = journal.get_run(run.run_id)["nodes"]
                assert [node["claims"] for node in nodes] == [
                    {"arm": 1},
                    {"arm": 1},
                    {"arm": 2},
                    {},
                    {"arm": 1},
                ]

    asyncio.run(scenario())


def test_checkpoint_is_encoded_once_and_read_as_independent_json(tmp_path):
    ticket = {"id": "设备/42", "meta": ["null", None, {}, False]}

    async def record(context, inputs):
        with patch.object(
            journal_module, "_json", wraps=journal_module._json
        ) as encode:
            context.checkpoint(ticket)
            encode.assert_called_once_with(ticket)
        return {}

    async def scenario():
        with SQLiteJournal(tmp_path / "cell.db") as journal:
            async with WorkflowEngine(
                [Action("record", record)], journal=journal
            ) as engine:
                run = engine.submit(Workflow((Node("n", "record"),)))
                assert (await run.wait(1)).status == RunStatus.SUCCEEDED
                node = journal.get_run(run.run_id)["nodes"][0]
                events = journal.events(run.run_id)
                rows = journal._db.execute("SELECT * FROM events ORDER BY sequence")
                assert events == [
                    dict(row, detail=json.loads(row["detail"])) for row in rows
                ]
                event = next(e for e in events if e["kind"] == "checkpoint")
                assert event["detail"] == node["checkpoint"] == ticket
                event["detail"]["meta"].clear()
                assert node["checkpoint"] == ticket
                tail = journal.events(run.run_id, after=event["sequence"] - 1)
                assert tail[0]["detail"] == ticket
                assert tail[1:] == events[-2:]
                node["output"]["value"] = 1
                assert node["claims"] == {}
                assert journal.get_run(run.run_id)["nodes"][0]["output"] == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("evict", [False, True])
def test_appending_one_event_does_not_scan_the_retained_history(tmp_path, evict):
    async def finish_work(size):
        # A dispatch and size-1 cancellations populate the audit trail in bulk.
        # Measure a single checkpoint at and just below capacity.
        limit = size + (1 if evict else 2)
        steps = 0
        entered = asyncio.Event()
        events = []

        def tick():
            nonlocal steps
            steps += 1
            return 0

        path = tmp_path / f"{size}.db"
        with SQLiteJournal(path, max_events_per_run=limit) as journal:

            async def hold(context, inputs):
                entered.set()
                await asyncio.wait_for(context.wait_cancelled(), 2)
                journal._db.set_progress_handler(tick, 1)
                try:
                    context.checkpoint({"ticket": 42})
                finally:
                    journal._db.set_progress_handler(None, 0)
                events.extend(journal.events(context.run_id))

            async with WorkflowEngine(
                [Action("hold", hold)], journal=journal, max_concurrency=1
            ) as engine:
                run = engine.submit(
                    Workflow(tuple(Node(str(i), "hold") for i in range(size)))
                )
                await asyncio.wait_for(entered.wait(), 2)
                assert run.cancel()
                assert (await run.wait(2)).status == RunStatus.CANCELLED
                assert not journal._event_counts
                assert len(events) == limit
                assert events[0]["kind"] == ("dispatch_intent" if evict else "admitted")
                assert events[-1]["kind"] == "checkpoint"
                assert journal.events(run.run_id)[-1]["kind"] == "finished"
                return steps

    small = asyncio.run(finish_work(8))
    large = asyncio.run(finish_work(1024))
    assert 0 < large < 3 * small


@pytest.mark.parametrize("status", ["succeeded", "unknown"])
def test_audit_pruning_skips_keyed_history(tmp_path, status):
    def measure(size):
        steps = 0

        def tick():
            nonlocal steps
            steps += 1
            return 0

        with SQLiteJournal(tmp_path / f"{size}.db") as journal:
            # Keep the same two unkeyed candidates amid a growing keyed history.
            outcome = "needs_attention" if status == "unknown" else "succeeded"
            runs = [(str(i), str(i), "hash", outcome) for i in range(size)]
            runs.extend((name, None, None, "succeeded") for name in ("older", "newer"))
            with journal._transaction() as db:
                db.executemany(
                    "INSERT INTO runs(run_id, idempotency_key, fingerprint, status, "
                    "submitted_at, node_count, finished_at) VALUES(?, ?, ?, ?, 1, 1, 2)",
                    runs,
                )
                db.execute(
                    "INSERT INTO nodes(run_id, node_id, action, status, claims, "
                    "lease_active) SELECT run_id, 'n', 'echo', "
                    "CASE WHEN status='needs_attention' THEN 'unknown' ELSE status END, "
                    "'{}', status='needs_attention' FROM runs"
                )
            db.set_progress_handler(tick, 1)
            try:
                assert journal.prune_completed_runs(1) == 1
            finally:
                db.set_progress_handler(None, 0)
            assert journal.get_run("older") is None
            assert journal.get_run("newer")["status"] == "succeeded"
            assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == size + 1
            return steps

    small = measure(8)
    large = measure(1024)
    assert 0 < large < 3 * small


def test_rolled_back_event_does_not_evict_a_committed_event(tmp_path):
    async def scenario():
        with SQLiteJournal(tmp_path / "cell.db", max_events_per_run=4) as journal:
            async with WorkflowEngine(
                [Action("echo", echo)], journal=journal
            ) as engine:
                run = engine.submit(Workflow((Node("n", "echo"),)))
                with pytest.raises(JournalError, match="abort event"):
                    with journal._transaction() as db:
                        journal._event(db, run.run_id, "n", "checkpoint", {"id": 1})
                        raise JournalError("abort event")
                assert (await run.wait(1)).status == RunStatus.SUCCEEDED
                assert [e["kind"] for e in journal.events(run.run_id)] == [
                    "admitted",
                    "dispatch_intent",
                    "settled",
                    "finished",
                ]

    asyncio.run(scenario())


def test_ignored_audit_eviction_rolls_back_reconciliation(tmp_path):
    async def lost(context, inputs):
        raise ExecutionUncertain("no acknowledgement")

    async def scenario():
        path = tmp_path / "cell.db"
        resources = [Resource("arm")]
        action = Action("move", lost, (ResourceClaim("arm"),))
        with SQLiteJournal(path, max_events_per_run=1) as journal:
            async with WorkflowEngine([action], resources, journal=journal) as engine:
                run = engine.submit(Workflow((Node("n", "move"),)))
                await run.wait(2)
                before = journal.events(run.run_id)
                operation = run.operation_id("n")
                journal._db.execute(
                    "CREATE TEMP TRIGGER ignore_trim BEFORE DELETE ON events "
                    "BEGIN SELECT RAISE(IGNORE); END"
                )
                with pytest.raises(JournalError, match="trim durable audit history"):
                    engine.confirm_quiescent(operation, evidence="stationary")
                assert operation in engine.resource_snapshot()["quarantined"]
                assert journal.events(run.run_id) == before
                assert journal.get_run(run.run_id)["nodes"][0]["lease_active"]
                assert not journal._event_counts

        with SQLiteJournal(path, max_events_per_run=1) as journal:
            async with WorkflowEngine([], resources, journal=journal) as engine:
                assert operation in engine.resource_snapshot()["quarantined"]
                engine.confirm_quiescent(operation, evidence="checked again")
                assert [e["kind"] for e in journal.events(run.run_id)] == ["reconciled"]
                assert not journal._event_counts

    asyncio.run(scenario())


def test_recovery_reuses_selected_ids_without_a_second_evidence_scan(tmp_path):
    checked = []

    def check(timestamp, evidence):
        checked.append(evidence)
        return journal_module._has_reconciliation(timestamp, evidence)

    with SQLiteJournal(tmp_path / "cell.db") as journal:
        with journal._transaction() as db:
            db.executemany(
                "INSERT INTO runs VALUES (?, ?, ?, 'needs_attention', 1, 1, 2)",
                [("done", None, None), ("a'?", "a", "hash"), ("b", "b", "hash")],
            )
            db.execute(
                "INSERT INTO nodes(run_id, node_id, action, status, claims, "
                "reconciled_at, reconciliation_evidence) "
                "SELECT run_id, 'n', 'read', 'unknown', '{}', 3, run_id FROM runs"
            )
        db.create_function("has_reconciliation", 2, check)
        expected = journal._load()
        assert [run["run_id"] for run in expected] == ["a'?", "b"]
        assert checked.count("done") == 1

        if hasattr(db, "setlimit"):
            # Force the indexed subquery fallback without a large fixture.
            db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 1)
            assert journal._load() == expected


def test_compact_run_index_upgrade_is_atomic_and_keeps_submission_order(tmp_path):
    path = tmp_path / "cell.db"
    with SQLiteJournal(path) as journal:
        with journal._transaction() as db:
            # An earlier v1 writer indexed the full random run ID.
            db.execute("DROP INDEX recovery_runs")
            db.execute(
                "CREATE INDEX recovery_runs ON runs(run_id) WHERE "
                "idempotency_key IS NOT NULL OR fingerprint IS NOT NULL "
                "OR finished_at IS NULL OR status='needs_attention'"
            )
            for key, size in (("z", 3), ("a", 1), ("m", 2)):
                db.execute(
                    "INSERT INTO runs VALUES(?, ?, 'hash', 'succeeded', 1, ?, 2)",
                    (key, key, size),
                )
                db.executemany(
                    "INSERT INTO nodes(run_id,node_id,action,status,claims) "
                    "VALUES (?, ?, 'echo', 'succeeded', '{}')",
                    ((key, str(i)) for i in range(size)),
                )
        version = db.execute("PRAGMA schema_version").fetchone()[0]

    with patch.object(
        SQLiteJournal, "_create_recovery_indexes", side_effect=sqlite3.OperationalError()
    ):
        with pytest.raises(JournalError):
            SQLiteJournal(path)
    with closing(sqlite3.connect(path)) as reader:
        assert reader.execute("PRAGMA schema_version").fetchone()[0] == version
        info = reader.execute("PRAGMA index_info(recovery_runs)").fetchone()
        assert info[2] == "run_id"

    async def restart():
        with SQLiteJournal(path) as journal:
            db = journal._db
            info = db.execute("PRAGMA index_info(recovery_runs)").fetchone()
            assert info[2] == "node_count"
            assert db.execute("PRAGMA user_version").fetchone()[0] == 1
            async with WorkflowEngine([], journal=journal) as engine:
                assert engine.prune_idempotency_keys(1) == 2
                assert engine.get_run_by_key("m").done
                assert journal.get_run("z")["idempotency_key"] is None
                assert journal.get_run("a")["idempotency_key"] is None
            return db.execute("PRAGMA schema_version").fetchone()[0]

    upgraded = asyncio.run(restart())
    with SQLiteJournal(path) as journal:
        assert journal._db.execute("PRAGMA schema_version").fetchone()[0] == upgraded
        assert [r["run_id"] for r in journal._load()] == ["m"]


def test_recovery_batches_retained_runs_in_submission_and_node_order(tmp_path):
    path = tmp_path / "cell.db"

    async def create():
        async def checkpoint(context, inputs):
            context.checkpoint({"ticket": context.operation_id, "pose": [[0.5]]})
            return inputs

        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [Action("read", checkpoint)], journal=journal
            ) as engine:
                expected = []
                for key in ("z", None, "a", "m"):
                    run = engine.submit(
                        Workflow(
                            (
                                Node("a", "read", after=("z",)),
                                Node("z", "read", {"key": key}),
                            )
                        ),
                        idempotency_key=key,
                    )
                    assert (await run.wait(2)).status == RunStatus.SUCCEEDED
                    if key is not None:
                        expected.append(journal.get_run(run.run_id))
                return expected

    expected = asyncio.run(create())
    # Simulate a v1 file with an extra audit field and no recovery indexes.
    with sqlite3.connect(path) as db:
        db.execute("DROP INDEX recovery_runs")
        db.execute("DROP INDEX recovery_nodes")
        db.execute("ALTER TABLE runs ADD COLUMN station TEXT DEFAULT 'cell'")
    db.close()
    for record in expected:
        record["station"] = "cell"
    with SQLiteJournal(path) as journal:
        assert journal._db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert journal.get_run(expected[0]["run_id"]) == expected[0]
        queries = []
        journal._db.set_trace_callback(queries.append)
        try:
            assert journal._load() == expected
        finally:
            journal._db.set_trace_callback(None)
        assert len(queries) <= 2

        async def restart():
            async with WorkflowEngine(
                [], journal=journal, max_events_per_run=1
            ) as engine:
                oldest = engine.get_run_by_key("z")
                assert engine.prune_idempotency_keys(1) == 2
                assert oldest.done and not oldest.cancel()
                assert oldest.explain("a")["blockers"] == []
                previous = await oldest.wait(1)
                previous.nodes["z"].output.clear()
                assert oldest.snapshot().nodes["z"].output == {"key": "z"}
                run = engine.get_run_by_key("m")
                newest = run.snapshot()
                assert newest.status is RunStatus.SUCCEEDED
                assert list(newest.nodes) == ["z", "a"]
                assert newest.nodes == run._results
                assert newest.nodes["z"] is not run._results["z"]
                assert newest.nodes["z"].output == {"key": "m"}
                newest.nodes["z"].checkpoint["pose"][0].clear()
                assert (await run.wait(1)).nodes["z"].checkpoint == {
                    "ticket": run.operation_id("z"),
                    "pose": [[0.5]],
                }
                assert [(e.node_id, e.sequence, e.kind) for e in run.events()] == [
                    ("a", 2, "recovered")
                ]
                assert run.events(after=2) == ()
                assert journal.prune_completed_runs(1) == 2
                assert journal.get_run(expected[1]["run_id"]) is not None

        asyncio.run(restart())


@pytest.mark.parametrize("limit", [1, 3, 8, 1 << 64])
def test_recovered_event_window_shares_its_cursor_with_reconciliations(tmp_path, limit):
    path = tmp_path / "cell.db"
    names = ("z", "a/b", "next", "end")

    async def first():
        async def lost(context, inputs):
            raise ExecutionUncertain("lost response")

        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [Action("lost", lost)], journal=journal
            ) as engine:
                workflow = Workflow(
                    tuple(Node(name, "lost") for name in names),
                    failure_policy=FailurePolicy.CONTINUE_INDEPENDENT,
                )
                run = engine.submit(workflow, idempotency_key="once")
                assert (await run.wait(2)).status is RunStatus.NEEDS_ATTENTION

    async def restart():
        with SQLiteJournal(path, max_events_per_run=limit) as journal:
            with patch(
                "orchestrion.workflow.run.WorkflowEvent", wraps=WorkflowEvent
            ) as make:
                async with WorkflowEngine(
                    [], journal=journal, max_events_per_run=limit
                ) as engine:
                    run = engine.get_run_by_key("once")
                    assert run.events(after=len(names)) == ()
                    make.assert_not_called()
                    assert run.events(after=len(names) - 1)[0].node_id == names[-1]
                    assert make.call_count == 1
                    expected = [(name, "recovered", None) for name in names]
                    initial = run.events()
                    assert initial == run.events()
                    statements = []
                    journal._db.set_trace_callback(statements.append)
                    for name in reversed(names):
                        engine.confirm_quiescent(run.operation_id(name), evidence=name)
                        keys = engine.scheduler_snapshot()["idempotency_keys"]
                        assert keys["prunable"] == int(name == names[0])
                        if name != names[0]:
                            assert engine.prune_idempotency_keys(0) == 0
                        expected.append((name, "reconciled", {"evidence": name}))
                        events = run.events()
                        assert events[-1] == run._events[-1]
                        assert events[-1] is not run._events[-1]
                        history = [(i, *entry) for i, entry in enumerate(expected, 1)]
                        assert [
                            (e.sequence, e.node_id, e.kind, e.detail) for e in events
                        ] == history[-limit:]
                        events[-1].detail.clear()
                        current = run.events()
                        assert current[-1].detail == {"evidence": name}
                        for cursor in range(len(expected) + 2):
                            assert run.events(after=cursor) == tuple(
                                e for e in current if e.sequence > cursor
                            )
                    journal._db.set_trace_callback(None)
                    counts = [
                        s for s in statements
                        if s.startswith("SELECT count(*) FROM events")
                    ]
                    assert len(counts) == 1
                    assert not journal._event_counts
                    assert engine.prune_idempotency_keys(0) == 1
                    audit = journal.events(run.run_id)
                    assert len(audit) == min(limit, 3 * len(names) + 2)
                    assert [e["node_id"] for e in audit if e["kind"] == "reconciled"] == (
                        list(reversed(names))[-limit:]
                    )

    asyncio.run(first())
    asyncio.run(restart())


def test_retention_counts_ignore_subclass_arithmetic(tmp_path):
    class Count(int):
        def __rsub__(self, other):
            return other

        def __lt__(self, other):
            return False

    async def scenario():
        with SQLiteJournal(tmp_path / "cell.db") as journal:
            async with WorkflowEngine(
                [Action("echo", echo)], journal=journal
            ) as engine:
                for key in ("first", "last"):
                    run = engine.submit(
                        Workflow((Node("read", "echo"),)), idempotency_key=key
                    )
                    await run.wait(2)
                for read in (run.events, engine.prune_idempotency_keys):
                    with pytest.raises(ValueError, match="nonnegative"):
                        read(Count(-1))
                assert engine.prune_idempotency_keys(Count(1)) == 1
                assert engine.get_run_by_key("last") is run
                assert journal.get_run(run.run_id)["idempotency_key"] == "last"

    asyncio.run(scenario())


def test_history_limits_beyond_sqlite_row_ids_preserve_reconciliation(tmp_path):
    async def lost(context, inputs):
        raise ExecutionUncertain("lost acknowledgement")

    async def scenario():
        limit = 1 << 64
        with SQLiteJournal(tmp_path / "cell.db", max_events_per_run=limit) as journal:
            async with WorkflowEngine(
                [Action("lost", lost)], journal=journal, max_events_per_run=limit
            ) as engine:
                run = engine.submit(Workflow((Node("n", "lost"),)))
                assert (await run.wait(1)).status == RunStatus.NEEDS_ATTENTION
                engine.confirm_quiescent(run.operation_id("n"), evidence="stopped")
                assert run.events()[-1].kind == "reconciled"
                assert run.events(after=limit) == ()
                assert journal.events(run.run_id)[-1]["kind"] == "reconciled"
                assert journal.events(run.run_id, after=limit) == []
                assert journal.prune_completed_runs(limit) == 0
                assert journal.prune_completed_runs(0) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["auto", "delete"])
def test_key_pruning_respects_the_connection_variable_limit(tmp_path, mode):
    async def scenario():
        with SQLiteJournal(tmp_path / "cell.db", journal_mode=mode) as journal:
            async with WorkflowEngine(
                [Action("echo", echo)], journal=journal
            ) as engine:
                graph = Workflow((Node("a", "echo"),))
                # SQLite must compare the suffix after the embedded NUL too.
                keys = [f"cycle'?-传感器-\0{i}" for i in range(33)]
                for key in keys:
                    await engine.submit(graph, idempotency_key=key).wait(1)
                db = journal._db
                for keep in (17, 1):
                    limited = keep == 1 and hasattr(db, "setlimit")
                    if limited:
                        db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 15)
                    statements = []
                    db.set_trace_callback(statements.append)
                    try:
                        assert engine.prune_idempotency_keys(keep) == 16
                    finally:
                        db.set_trace_callback(None)
                    assert statements.count("COMMIT") == 1
                    updates = [s for s in statements if s.startswith("UPDATE ")]
                    assert len(updates) == (16 if limited else 1)
                    stored = [run["idempotency_key"] for run in journal._load()]
                    assert stored == keys[-keep:]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["auto", "delete"])
def test_wide_key_pruning_commits_all_groups_or_none(tmp_path, mode):
    path = tmp_path / "cell.db"
    keys = [f"cycle-{i}" for i in range(530)]
    with SQLiteJournal(path, journal_mode=mode) as journal:
        with journal._transaction() as db:
            db.executemany(
                "INSERT INTO runs VALUES (?, ?, 'hash', 'succeeded', 1, 1, 2)",
                zip(keys, keys),
            )
            db.execute(
                "INSERT INTO nodes(run_id, node_id, action, status, claims) "
                "SELECT run_id, 'n', 'read', 'succeeded', '{}' FROM runs"
            )

    async def prune(*, fail):
        with SQLiteJournal(path, journal_mode=mode) as journal:
            async with WorkflowEngine([], journal=journal) as engine:
                db = journal._db
                if fail:
                    # An ignored row in the final group must undo earlier groups.
                    db.execute(
                        "CREATE TEMP TRIGGER ignore_last BEFORE UPDATE ON runs "
                        "WHEN OLD.idempotency_key='cycle-528' "
                        "BEGIN SELECT RAISE(IGNORE); END"
                    )
                    with pytest.raises(JournalError, match="during key pruning"):
                        engine.prune_idempotency_keys(1)
                    assert all(engine.get_run_by_key(k) is not None for k in keys)
                    return
                counts = engine.scheduler_snapshot()["idempotency_keys"]
                assert counts["retained"] == len(keys)
                if mode == "delete" and hasattr(db, "setlimit"):
                    db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 32)
                    expected = 17
                else:
                    expected = 3
                statements = []
                db.set_trace_callback(statements.append)
                try:
                    assert engine.prune_idempotency_keys(1) == 529
                finally:
                    db.set_trace_callback(None)
                assert sum(s.startswith("UPDATE ") for s in statements) == expected
                assert statements.count("COMMIT") == 1

    asyncio.run(prune(fail=True))
    asyncio.run(prune(fail=False))
    with SQLiteJournal(path) as journal:
        assert [r["idempotency_key"] for r in journal._load()] == keys[-1:]


@pytest.mark.parametrize("mode", ["auto", "delete"])
@pytest.mark.parametrize("size", [2, 16])
@pytest.mark.parametrize("failure", ["ignored", "conflict"])
def test_partial_key_pruning_keeps_all_keys_in_memory_and_on_disk(
    tmp_path, size, mode, failure
):
    async def scenario():
        with SQLiteJournal(tmp_path / "cell.db", journal_mode=mode) as journal:
            async with WorkflowEngine(
                [Action("echo", echo)], journal=journal
            ) as engine:
                workflow = Workflow((Node("a", "echo"),))
                keys = "abcdefghijklmnop"[:size]
                for key in keys:
                    await engine.submit(workflow, idempotency_key=key).wait(2)
                if failure == "ignored":
                    journal._db.execute(
                        "CREATE TEMP TRIGGER ignore_prune BEFORE UPDATE ON runs "
                        "WHEN OLD.idempotency_key='b' BEGIN SELECT RAISE(IGNORE); END"
                    )
                    error = "during key pruning"
                else:
                    # The second cleared key conflicts with the first one.
                    journal._db.execute(
                        "CREATE UNIQUE INDEX reject_batch ON runs(status) "
                        "WHERE idempotency_key IS NULL"
                    )
                    error = "journal transaction failed"
                with pytest.raises(JournalError, match=error):
                    engine.prune_idempotency_keys(0)
                assert not journal._db.in_transaction
                assert (
                    engine.scheduler_snapshot()["idempotency_keys"]["prunable"] == size
                )
                for key in keys:
                    run = engine.get_run_by_key(key)
                    assert journal.get_run(run.run_id)["idempotency_key"] == key

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        "idempotency_key=NULL",
        "idempotency_key='  '",
        "idempotency_key=X'6F6E6365'",
        "fingerprint=NULL",
    ],
)
def test_invalid_durable_key_blocks_replay_and_pruning(tmp_path, change):
    path = tmp_path / "cell.db"
    calls = []

    async def record(context, inputs):
        calls.append(context.run_id)

    async def scenario():
        graph = Workflow((Node("once", "record"),))
        actions = [Action("record", record)]
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(actions, journal=journal) as engine:
                run = engine.submit(graph, idempotency_key="once")
                await run.wait(2)
            # Simulate an earlier writer whose adapter stored an unusable key.
            journal._db.execute("UPDATE runs SET " + change)
            journal._db.execute("DROP INDEX recovery_runs")
            journal._db.execute(
                "CREATE INDEX recovery_runs ON runs(run_id) WHERE "
                "idempotency_key IS NOT NULL OR finished_at IS NULL "
                "OR status='needs_attention'"
            )

        with SQLiteJournal(path) as journal:
            index = journal._db.execute(
                "SELECT sql FROM sqlite_master WHERE name='recovery_runs'"
            ).fetchone()[0]
            assert "fingerprint IS NOT NULL" in index
            assert journal.prune_completed_runs(0) == 0
            assert journal.get_run(run.run_id)["status"] == "succeeded"
            engine = WorkflowEngine(actions, journal=journal)
            with pytest.raises(JournalError, match="submission identity.*" + run.run_id):
                engine.submit(graph, idempotency_key="once")
            assert engine.resource_snapshot()["recovery_pending"]
            assert calls == [run.run_id]

    asyncio.run(scenario())


def test_sqlite_adapters_cannot_rewrite_operation_identity_or_evidence(tmp_path):
    path = tmp_path / "cell.db"
    calls = []

    class Label(str):
        def __conform__(self, protocol):
            return "adapted"

        def __str__(self):
            return "display"

        def strip(self):
            return "not blank"

    async def lost(context, inputs):
        calls.append(context.operation_id)
        raise ExecutionUncertain("missing response")

    async def first():
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [Action("move", lost, version=Label("v1"))], journal=journal
            ) as engine:
                run = engine.submit(
                    Workflow((Node(Label("lift/1"), Label("move")),)),
                    idempotency_key=Label("once"),
                )
                assert (await run.wait(2)).status is RunStatus.NEEDS_ATTENTION
                operation = run.operation_id("lift/1")
                with pytest.raises(KeyError):
                    engine.confirm_quiescent(UserString(operation), evidence="idle")
                with pytest.raises(ValueError, match="quiescence evidence"):
                    engine.confirm_quiescent(operation, evidence=Label(" \t "))
                assert operation in engine.resource_snapshot()["quarantined"]
                engine.confirm_quiescent(
                    Label(operation), evidence=Label("verified idle")
                )
                node = journal.get_run(Label(run.run_id))["nodes"][0]
                assert node["reconciliation_evidence"] == "verified idle"
                assert journal.events(Label(run.run_id))[-1]["detail"] == {
                    "evidence": "verified idle"
                }

    async def restart():
        with SQLiteJournal(path) as journal:
            async with WorkflowEngine(
                [Action("move", lost, version="v1")], journal=journal
            ) as engine:
                run = engine.submit(
                    Workflow((Node("lift/1", "move"),)), idempotency_key="once"
                )
                result = await run.wait(2)
                assert calls == [run.operation_id("lift/1")]
                assert engine.get_run_by_key(Label("once")) is run
                assert result.nodes["lift/1"].action == "move"
                assert result.nodes["lift/1"].action_version == "v1"
                assert not engine.resource_snapshot()["quarantined"]

    asyncio.run(first())
    asyncio.run(restart())
