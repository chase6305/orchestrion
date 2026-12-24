"""Opt-in SQLite execution journal with one process owner and conservative recovery.

The journal stores final data and dispatch intents, never executable Python or
plans to replay. Commits use WAL/FULL on fixed SQLite releases and rollback/EXTRA
otherwise. Use a local filesystem with working SQLite locks; this is not a
distributed command ownership service.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
import weakref
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, NamedTuple, Optional, Sequence, Union

from .model import (
    NodeResult,
    NodeStatus,
    RunStatus,
    _name,
    _nonnegative_int,
    _positive_int,
)

try:
    import sqlite3
except ImportError:
    # Some embedded Python builds omit the optional _sqlite3 extension. Keeping
    # the journal optional must not prevent in-memory workflows from importing.
    sqlite3 = None

_APPLICATION_ID = 0x4F524348
_VERSION = 1
_MAX_ROWID = (1 << 63) - 1
_MAX_KEYS_PER_UPDATE = 256
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_ENCODER = json.JSONEncoder(allow_nan=False, separators=(",", ":"), ensure_ascii=True)
_STATUS_DETAILS = {
    _ENCODER.encode(status.value): status.value
    for statuses in (NodeStatus, RunStatus)
    for status in statuses
}


class _NodeRow(NamedTuple):
    """Select columns by name so the physical order in a v1 file is immaterial."""

    run_id: str
    node_id: str
    action: str
    action_version: Optional[str]
    status: str
    output: Optional[str]
    error: Optional[str]
    started_at: Optional[float]
    finished_at: Optional[float]
    feedback_dropped: int
    claims: str
    lease_active: int
    checkpoint: Optional[str]
    reconciled_at: Optional[float]
    reconciliation_evidence: Optional[str]


_RUN_COLUMNS = (
    "runs.run_id, runs.idempotency_key, runs.fingerprint, runs.status, "
    "runs.node_count, runs.finished_at"
)
_NODE_COLUMNS = ",".join(_NodeRow._fields)
_NodeFactory = Callable[[dict, _NodeRow], Optional[NodeResult]]


@dataclass
class _RecoveryUpdate:
    """Every interrupted node with this prior state gets the same transition."""

    status: NodeStatus
    error: str
    finished_at: float
    count: int = 0


# Keep Python functions out of the on-disk indexes so existing v1 writers can
# still use the database. Recovery and pruning share the protection checks.
# Older SDK adapters could store NULL for a real key. A surviving fingerprint
# must protect the record from pruning and bring it into recovery.
_RETAINED_RUN = (
    "idempotency_key IS NOT NULL OR fingerprint IS NOT NULL OR finished_at IS NULL"
)
_TRACKED_RUN = f"{_RETAINED_RUN} OR status='needs_attention'"
_TRACKED_NODE = "lease_active<>0 OR status IN ('running','cancelling','unknown')"
# A needs_attention header still protects the run if the last unknown node
# is missing. Repeat the partial index predicate so the status lookup skips
# ordinary completed operations even when the unknown node comes last.
_MISSING_OPERATION = f"""
    node_count<>(SELECT count(*) FROM nodes WHERE nodes.run_id=runs.run_id)
    OR NOT EXISTS (
        SELECT 1 FROM nodes WHERE nodes.run_id=runs.run_id
        AND ({_TRACKED_NODE}) AND status='unknown'
    )
"""
_UNRESOLVED_NODE = f"""
    ({_TRACKED_NODE}) AND (
        lease_active<>0 OR status<>'unknown'
        OR NOT has_reconciliation(reconciled_at, reconciliation_evidence)
    )
"""
_RECOVERY_RUN = f"({_TRACKED_RUN}) AND ({_RETAINED_RUN} OR {_MISSING_OPERATION})"
_RECOVERY_IDS = f"""
    SELECT run_id FROM runs WHERE {_RECOVERY_RUN}
    UNION
    SELECT run_id FROM nodes WHERE {_UNRESOLVED_NODE}
"""
# Sort and deduplicate integer IDs before fetching keys and fingerprints.
# Ordering a bare rowid can lead SQLite to scan all runs for an empty result.
# The cast lets it use the sparse recovery index. Both LEFT JOINs preserve a
# missing header as a NULL record so an orphaned lease still blocks recovery.
_RECOVERY_SOURCE = f"""
    FROM (
        SELECT CAST(rowid AS INTEGER) AS id FROM runs WHERE {_RECOVERY_RUN}
        UNION
        SELECT runs.rowid
        FROM (SELECT DISTINCT run_id FROM nodes WHERE {_UNRESOLVED_NODE}) AS active
        LEFT JOIN runs ON runs.run_id=active.run_id
    ) AS required
    LEFT JOIN runs ON runs.rowid=required.id ORDER BY required.id
"""


def _has_reconciliation(timestamp: Any, evidence: Any) -> bool:
    """Require a finite recorded time and the same text as confirm_quiescent()."""
    return (
        isinstance(timestamp, (int, float))
        and math.isfinite(timestamp)
        and isinstance(evidence, str)
        and bool(evidence.strip())
    )


def _history_offset(value: int, label: str) -> int:
    """Larger cursors and offsets already cover every generated SQLite row ID."""
    return min(_nonnegative_int(value, label), _MAX_ROWID)


def _placeholders(count: int) -> str:
    """Bind a nonempty group that fits the connection's variable limit."""
    return "?," * (count - 1) + "?"


def _wal_reset_fixed(version: tuple) -> bool:
    """SQLite's 2026 WAL-reset fix, including its documented backport branches.

    https://www.sqlite.org/wal.html#the_wal_reset_bug
    """
    return (
        version >= (3, 51, 3)
        or (3, 50, 7) <= version < (3, 51, 0)
        or (3, 44, 6) <= version < (3, 45, 0)
    )


class JournalError(RuntimeError):
    """Durable state could not be read or committed; stop admitting device work."""


class JournalInUse(JournalError):
    """The journal has another owner or a conflicting operation in progress."""


def _check_journal_text(value: str, label: str) -> None:
    """Reject unencodable identifiers and evidence before a SQLite write."""
    if not value.isascii() and _SURROGATE.search(value):
        raise ValueError(f"{label} must be valid UTF-8 text for SQLite")


def _journal_diagnostic(value: str) -> str:
    """A filename decoded with surrogateescape must not lose a device result."""
    if value.isascii() or not _SURROGATE.search(value):
        return value
    return value.encode("utf-8", "backslashreplace").decode("utf-8")


def _json(value: Any) -> str:
    return "null" if value is None else _ENCODER.encode(value)


def _unique_fields(pairs) -> dict:
    """Never let JSON silently discard a resource reservation or a ticket."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise JournalError("duplicate JSON object key in journal")
    return fields


def _finite_float(value: str) -> float:
    # parse_constant handles NaN and Infinity. A valid exponent such as
    # 1e9999 can also overflow the float used for a live workflow result.
    number = float(value)
    if not math.isfinite(number):
        raise JournalError("nonfinite JSON number in journal")
    return number


_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_fields,
    parse_float=_finite_float,
    parse_constant=_finite_float,
)


def _read_json(value: Optional[str]) -> Any:
    # No output and empty claims are common for entire graphs. Each caller
    # still gets its own mutable containers.
    if value is None or value == "null":
        return None
    if value == "{}":
        return {}
    if not isinstance(value, str):
        raise JournalError("invalid JSON storage in journal")
    try:
        return _DECODER.decode(value)
    except RecursionError as exc:
        raise JournalError("journal JSON exceeds the decoder nesting limit") from exc


def _read_claims(value: str) -> dict:
    claims = _read_json(value)
    if not isinstance(claims, dict):
        raise JournalError("durable operation has invalid resource claims")
    return claims


def _event_detail(kind: str, value: Optional[str]) -> Any:
    """Share known status strings. Decode all other JSON independently."""
    if kind in ("settled", "finished", "recovered"):
        status = _STATUS_DETAILS.get(value)
        if status is not None:
            return status
    return _read_json(value)


def _pending_nodes(run_id: str, compiled) -> Iterator[tuple]:
    """Reuse adjacent immutable action claims without retaining a graph cache."""
    previous, encoded = (), "{}"
    for item in compiled:
        if item.claims is not previous:
            previous = item.claims
            encoded = _json({claim.resource: claim.units for claim in previous})
        yield (
            run_id,
            item.node_id,
            item.action,
            item.action_version,
            "pending",
            encoded,
        )


class SQLiteJournal:
    """Caller-owned durable history for one WorkflowEngine, on one thread.

    Keep this context outside the engine context. Closing an active engine's
    journal is rejected. A journal binds to at most one engine; open a new journal
    after closing the previous engine and journal to recover its device domain.
    The ``.owner`` sidecar is a SQLite lifetime lock and must not be deleted while
    an owner is alive. Process exit releases the lock automatically.

    With ``result_batch_size > 1``, adjacent successful operations in one run
    may commit together by the next scheduler turn. A crash before that commit
    leaves the entire pending group uncertain. The default commits each
    independent result immediately. Dispatch and checkpoints always stay durable.
    """

    def __init__(
        self,
        path: Union[str, os.PathLike],
        *,
        max_events_per_run: int = 1000,
        journal_mode: str = "auto",
        result_batch_size: int = 1,
    ) -> None:
        if sqlite3 is None:
            raise JournalError("this Python build has no SQLite support")
        _positive_int(max_events_per_run, "max_events_per_run")
        _positive_int(result_batch_size, "result_batch_size")
        self._result_batch_size = int.__int__(result_batch_size)
        journal_mode = _name(journal_mode, "journal_mode")
        if journal_mode not in {"auto", "wal", "delete"}:
            raise ValueError("journal_mode must be auto, wal or delete")
        wal_supported = _wal_reset_fixed(sqlite3.sqlite_version_info)
        if journal_mode == "wal" and not wal_supported:
            raise JournalError("WAL mode requires SQLite with the WAL-reset fix")
        mode = (
            ("wal" if wal_supported else "delete")
            if journal_mode == "auto"
            else journal_mode
        )
        if str(path) == ":memory:":
            raise ValueError("a durable journal requires a filesystem path")
        self.path = str(Path(path).expanduser().resolve())
        self._event_limit = min(int.__int__(max_events_per_run), _MAX_ROWID)
        # Track active runs and histories still receiving reconciliations.
        # A reopened journal can have a different retention limit.
        self._event_counts: Dict[str, int] = {}
        self._pid = os.getpid()
        self._owner = None
        self._bound = False
        self._writing = False
        self._db = None
        self._lock = None
        connection_options = {"timeout": 0, "isolation_level": None}
        if hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL"):
            connection_options["autocommit"] = sqlite3.LEGACY_TRANSACTION_CONTROL
        try:
            # A separate database lets the real journal commit while ownership
            # stays exclusive across commits, connections, and process crashes.
            self._lock = sqlite3.connect(self.path + ".owner", **connection_options)
            try:
                self._lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                raise JournalInUse(
                    "journal already has an owner: " + self.path
                ) from exc
            self._db = sqlite3.connect(self.path, **connection_options)
            self._db.row_factory = sqlite3.Row
            self._db.create_function("has_reconciliation", 2, _has_reconciliation)
            # Initialize rollback-mode databases atomically before changing mode;
            # an unrelated database must be rejected without changing its header.
            self._db.execute("PRAGMA synchronous=EXTRA")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._initialize()
            selected = self._db.execute("PRAGMA journal_mode=" + mode).fetchone()[0]
            if selected != mode:
                raise JournalError("SQLite cannot enable journal mode: " + mode)
            self.journal_mode = selected
            sync = "FULL" if mode == "wal" else "EXTRA"
            self._db.execute("PRAGMA synchronous=" + sync)
            self.synchronous = self._db.execute("PRAGMA synchronous").fetchone()[0]
            if self.synchronous != (2 if mode == "wal" else 3):
                raise JournalError("SQLite cannot enable durable synchronization")
            self._ensure_recovery_indexes()
        except (OSError, sqlite3.Error, JournalError) as exc:
            if self._db is not None:
                self._db.close()
                self._db = None
            if self._lock is not None:
                self._lock.close()
                self._lock = None
            if isinstance(exc, JournalError):
                raise
            raise JournalError("cannot open journal: " + self.path) from exc

    def _initialize(self) -> None:
        app = self._db.execute("PRAGMA application_id").fetchone()[0]
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if app == _APPLICATION_ID and version == _VERSION:
            return
        table = self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table'"
        ).fetchone()
        if app or version or table:
            raise JournalError("unsupported or unrelated journal database")
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE runs ("
                "run_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE, "
                "fingerprint TEXT, status TEXT NOT NULL, submitted_at REAL NOT NULL, "
                "node_count INTEGER NOT NULL CHECK(node_count>0), "
                "finished_at REAL)"
            )
            db.execute(
                "CREATE TABLE nodes ("
                "run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, "
                "node_id TEXT NOT NULL, action TEXT NOT NULL, action_version TEXT, status TEXT NOT NULL, "
                "output TEXT, error TEXT, started_at REAL, finished_at REAL, "
                "feedback_dropped INTEGER NOT NULL DEFAULT 0, claims TEXT NOT NULL, "
                "lease_active INTEGER NOT NULL DEFAULT 0, checkpoint TEXT, "
                "reconciled_at REAL, reconciliation_evidence TEXT, "
                "PRIMARY KEY(run_id, node_id))"
            )
            db.execute(
                "CREATE TABLE events ("
                "sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
                "run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE, "
                "node_id TEXT, kind TEXT NOT NULL, timestamp REAL NOT NULL, detail TEXT)"
            )
            db.execute("CREATE INDEX events_run ON events(run_id, sequence)")
            self._create_recovery_indexes(db)
            db.execute("PRAGMA application_id={}".format(_APPLICATION_ID))
            db.execute("PRAGMA user_version={}".format(_VERSION))

    @staticmethod
    def _create_recovery_indexes(db) -> None:
        # Recovery scans this subset for rowids. Its leading column only
        # needs to be small and stable. Repeated node counts keep adjacent
        # submissions together instead of scattering them by random run ID.
        db.execute(
            "CREATE INDEX IF NOT EXISTS recovery_runs ON runs(node_count) "
            f"WHERE {_TRACKED_RUN}"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS recovery_nodes ON nodes(run_id) "
            f"WHERE {_TRACKED_NODE}"
        )

    def _ensure_recovery_indexes(self) -> None:
        """Upgrade v1 journals once, after verifying ownership and mode."""
        indexes = dict(
            self._db.execute(
                "SELECT name,sql FROM sqlite_master WHERE type='index' "
                "AND name IN ('recovery_runs', 'recovery_nodes')"
            )
        )
        # Replace only the two run-ID indexes produced by earlier v1 writers.
        # The first also omitted orphaned fingerprints from the predicate.
        previous = "CREATE INDEX recovery_runs ON runs(run_id) WHERE "
        stale = indexes.get("recovery_runs") in (
            previous + "idempotency_key IS NOT NULL OR finished_at IS NULL "
            "OR status='needs_attention'",
            previous + _TRACKED_RUN,
        )
        if len(indexes) == 2 and not stale:
            return
        with self._transaction() as db:
            if stale:
                db.execute("DROP INDEX recovery_runs")
            self._create_recovery_indexes(db)

    @property
    def closed(self) -> bool:
        return self._db is None

    def _check_open(self) -> None:
        if self.closed:
            raise JournalError("journal is closed")
        if os.getpid() != self._pid:
            raise JournalInUse("an inherited journal cannot be used after fork")
        self._check_idle()

    def _check_idle(self) -> None:
        if self._writing:
            raise JournalInUse("journal write is in progress")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._check_open()
        committed = False
        # Reject reentry before the connection context. A nested BEGIN failure
        # would otherwise roll back the outer dispatch and let later statements
        # autocommit. Include callbacks from BEGIN itself and from COMMIT.
        self._writing = True
        try:
            with self._db:
                # Connection context managers alone do not begin a transaction
                # for DDL. Schema creation and header versions must be atomic too.
                self._db.execute("BEGIN IMMEDIATE")
                yield self._db
                # Connection.__exit__ silently succeeds after an early rollback.
                if not self._db.in_transaction:
                    raise JournalError("journal transaction ended before commit")
            committed = True
        except (sqlite3.Error, OSError) as exc:
            raise JournalError("journal transaction failed: " + str(exc)) from exc
        finally:
            if not committed:
                # A batch may have advanced multiple counts before rollback.
                self._event_counts.clear()
            self._writing = False

    def _bind(self, engine) -> None:
        self._check_open()
        if self._bound:
            raise JournalInUse(
                "journal is already bound; open a new journal to recover"
            )
        self._owner = weakref.ref(engine)
        self._bound = True

    def _event(
        self, db, run_id, node_id, kind, detail=None, *, trim=True, encoded=False
    ) -> None:
        cursor = db.execute(
            "INSERT INTO events(run_id,node_id,kind,timestamp,detail) VALUES(?,?,?,?,?)",
            (run_id, node_id, kind, time.time(), detail if encoded else _json(detail)),
        )
        if cursor.rowcount != 1:
            raise JournalError("missing durable audit event: " + kind)
        if run_id in self._event_counts:
            self._event_counts[run_id] += 1
        if trim:
            self._trim_events(db, run_id)

    def _trim_events(self, db, run_id) -> None:
        count = self._event_counts.get(run_id)
        if count is None:
            # Count once on the first late append or after a rollback, not on
            # every acknowledgement of a wide interrupted dispatch.
            count = db.execute(
                "SELECT count(*) FROM events WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            self._event_counts[run_id] = count
        excess = count - self._event_limit
        if excess <= 0:
            return
        # Seek from the nearer end of the per-run index. A single append
        # evicts one row even when other runs' sequences interleave.
        if excess <= self._event_limit:
            order, offset = "ASC", excess - 1
        else:
            order, offset = "DESC", self._event_limit
        cursor = db.execute(
            "DELETE FROM events WHERE run_id=? AND sequence <= ("
            "SELECT sequence FROM events WHERE run_id=? "
            f"ORDER BY sequence {order} LIMIT 1 OFFSET ?)",
            (run_id, run_id, offset),
        )
        if cursor.rowcount != excess:
            raise JournalError("failed to trim durable audit history")
        self._event_counts[run_id] = self._event_limit

    def _admit(self, run, compiled, fingerprint) -> None:
        with self._transaction() as db:
            cursor = db.execute(
                "INSERT INTO runs(run_id,idempotency_key,fingerprint,status,submitted_at,node_count) "
                "VALUES(?,?,?,?,?,?)",
                (
                    run.run_id,
                    run.idempotency_key,
                    fingerprint,
                    "running",
                    time.time(),
                    len(compiled),
                ),
            )
            if cursor.rowcount != 1:
                raise JournalError("missing durable run during admission")
            cursor = db.executemany(
                "INSERT INTO nodes(run_id,node_id,action,action_version,status,claims) "
                "VALUES(?,?,?,?,?,?)",
                _pending_nodes(run.run_id, compiled),
            )
            if cursor.rowcount != len(compiled):
                raise JournalError("missing durable operations during admission")
            self._event_counts[run.run_id] = 0
            self._event(db, run.run_id, None, "admitted")

    def _start(self, run_id: str, result: NodeResult) -> None:
        self._start_many(((run_id, result),))

    def _start_many(self, records) -> None:
        """Commit a dispatch barrier before any of its adapters may enter."""
        with self._transaction() as db:
            affected_run_ids = set()
            for run_id, result in records:
                cursor = db.execute(
                    "UPDATE nodes SET status='running', started_at=?, lease_active=1 "
                    "WHERE run_id=? AND node_id=?",
                    (result.started_at, run_id, result.node_id),
                )
                if cursor.rowcount != 1:
                    raise JournalError(
                        "missing durable operation record before dispatch"
                    )
                self._event(db, run_id, result.node_id, "dispatch_intent", trim=False)
                affected_run_ids.add(run_id)
            # Readers only see the committed batch, so trim each run once while
            # preserving both the exact history limit and transaction atomicity.
            for run_id in affected_run_ids:
                self._trim_events(db, run_id)

    def _settle(
        self, run_id: str, result: NodeResult, outcome: Optional[RunStatus]
    ) -> None:
        self._settle_many(run_id, (result,), outcome)

    def _settle_many(
        self, run_id: str, results, outcome: Optional[RunStatus]
    ) -> None:
        """Commit one synchronous graph transition, including its skipped nodes."""
        finish_error = None
        with self._transaction() as db:
            for result in results:
                cursor = db.execute(
                    "UPDATE nodes SET status=?, output=?, error=?, started_at=?, "
                    "finished_at=?, feedback_dropped=?, lease_active=? "
                    "WHERE run_id=? AND node_id=?",
                    (
                        result.status.value,
                        _json(result.output),
                        result.error,
                        result.started_at,
                        result.finished_at,
                        result.feedback_dropped,
                        int(result.status == NodeStatus.UNKNOWN),
                        run_id,
                        result.node_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise JournalError("missing durable operation result record")
                self._event(
                    db, run_id, result.node_id, "settled", result.status.value, trim=False
                )
            self._trim_events(db, run_id)
            if outcome is not None:
                # Share the last commit, but keep confirmed results if SQLite
                # rejects just the header or its event. A full rollback still
                # leaves the original intent for conservative recovery.
                db.execute("SAVEPOINT finish")
                try:
                    self._finish(db, run_id, outcome)
                except (Exception, asyncio.CancelledError) as exc:
                    if not db.in_transaction:
                        raise
                    db.execute("ROLLBACK TO finish")
                    finish_error = exc
                self._event_counts.pop(run_id, None)
        if finish_error is not None:
            raise finish_error

    def _finish(self, db, run_id: str, status: RunStatus) -> None:
        cursor = db.execute(
            "UPDATE runs SET status=?, finished_at=? WHERE run_id=?",
            (status.value, time.time(), run_id),
        )
        if cursor.rowcount != 1:
            raise JournalError("missing durable run record")
        self._event(db, run_id, None, "finished", status.value)

    def _checkpoint(self, run_id: str, node_id: str, data: Any) -> None:
        with self._transaction() as db:
            payload = _json(data)
            cursor = db.execute(
                "UPDATE nodes SET checkpoint=? WHERE run_id=? AND node_id=?",
                (payload, run_id, node_id),
            )
            if cursor.rowcount != 1:
                raise JournalError("missing durable checkpoint record")
            self._event(db, run_id, node_id, "checkpoint", payload, encoded=True)

    def _reconcile(self, run_id: str, node_id: str, evidence: str, last: bool) -> None:
        with self._transaction() as db:
            cursor = db.execute(
                "UPDATE nodes SET lease_active=0, reconciled_at=?, reconciliation_evidence=? "
                "WHERE run_id=? AND node_id=? AND status='unknown' AND lease_active=1",
                (time.time(), evidence, run_id, node_id),
            )
            if cursor.rowcount != 1:
                raise JournalError("missing durable reconciliation record")
            self._event(db, run_id, node_id, "reconciled", {"evidence": evidence})
            if last:
                self._event_counts.pop(run_id, None)

    def _variable_limit(self) -> int:
        if hasattr(self._db, "getlimit"):
            return self._db.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
        return 999  # SQLite's historical default on older Python builds.

    def _prune_keys(self, keys: Sequence[str]) -> None:
        # A conflict must roll back the whole transaction, so SQLite can
        # skip a separate statement journal for each update in WAL.
        update = (
            "UPDATE OR ROLLBACK runs SET idempotency_key=NULL, fingerprint=NULL "
            "WHERE idempotency_key"
        )
        with self._transaction() as db:
            # Bound the temporary IN index and reuse the same prepared SQL
            # for full groups. Small removals are faster with a point update.
            size = len(keys)
            if size >= 16:
                size = min(_MAX_KEYS_PER_UPDATE, self._variable_limit())
            if size < 16:
                changed = db.executemany(update + "=?", zip(keys)).rowcount
            else:
                changed = 0
                for start in range(0, len(keys), size):
                    group = keys[start : start + size]
                    slots = _placeholders(len(group))
                    changed += db.execute(f"{update} IN ({slots})", group).rowcount
            if changed != len(keys):
                raise JournalError("missing durable submission during key pruning")

    def _load(self, *, node_factory: Optional[_NodeFactory] = None) -> list:
        """Load keyed history and all unfinished/unreconciled device work."""
        self._check_open()
        try:
            return self._read_runs(node_factory=node_factory)
        except (sqlite3.Error, ValueError) as exc:
            raise JournalError("cannot load journal") from exc

    def _node_rows(self, records: dict, *, recovery: bool):
        """Fetch selected operations in insertion order without sorting payloads."""
        # Reuse the selected IDs. Repeating the recovery query can recheck a
        # long history of reconciliation evidence just to restore one run.
        if len(records) <= self._variable_limit():
            required, params = _placeholders(len(records)), tuple(records)
        else:
            # Keep two queries even for histories over SQLite's bind limit.
            required, params = _RECOVERY_IDS, ()
        # Sort only integer row IDs, not potentially large output/checkpoint
        # payloads. Node IDs need not be in lexical order within a workflow.
        projection = _NODE_COLUMNS if recovery else "*"
        rows = self._db.execute(
            f"SELECT {projection} FROM nodes WHERE rowid IN ("
            f"SELECT rowid FROM nodes WHERE run_id IN ({required})) ORDER BY rowid",
            params,
        )
        rows.row_factory = None
        return rows

    def _run_headers(self, run_id: Optional[str], *, recovery: bool) -> dict:
        projection = _RUN_COLUMNS if recovery else "runs.*"
        if run_id is None:
            headers = self._db.execute(f"SELECT {projection} {_RECOVERY_SOURCE}")
        else:
            headers = self._db.execute(
                f"SELECT {projection} FROM runs WHERE run_id=?", (run_id,)
            )
        headers.row_factory = None
        columns = tuple(field[0] for field in headers.description)
        run_column = columns.index("run_id")
        records = {}
        for values in headers:
            identity = values[run_column]
            if identity is None:
                raise JournalError("durable operation is missing its run")
            _name(identity, "run ID")
            if recovery:
                _, key, fingerprint, status, count, finished = values
                record = {
                    "run_id": identity,
                    "idempotency_key": key,
                    "fingerprint": fingerprint,
                    "status": status,
                    "node_count": count,
                    "finished_at": finished,
                }
                if key is None and fingerprint is None:
                    # Unkeyed recovery needs counts. Public get_run() still
                    # returns all results, including records needing inspection.
                    record["status_counts"] = Counter()
                elif not (
                    isinstance(key, str)
                    and key.strip()
                    and isinstance(fingerprint, str)
                    and fingerprint.strip()
                ):
                    raise JournalError(
                        "invalid durable submission identity for run " + identity
                    )
            else:
                record = dict(zip(columns, values))
            record["nodes"] = []
            records[identity] = record
        return records

    def _read_runs(
        self,
        run_id: Optional[str] = None,
        *,
        node_factory: Optional[_NodeFactory] = None,
    ) -> list:
        """Read headers and nodes in insertion order with two indexed queries."""
        recovery = node_factory is not None
        records = self._run_headers(run_id, recovery=recovery)
        if not records:
            return []
        rows = self._node_rows(records, recovery=recovery)
        columns = tuple(field[0] for field in rows.description)
        run_column = columns.index("run_id")
        lease_column = columns.index("lease_active")
        labels = {}
        previous_claims, cached = "{}", {}
        for values in rows:
            record = records.get(values[run_column])
            if record is None:
                raise JournalError("durable operation is missing its run")
            if values[lease_column] not in (0, 1):
                raise JournalError("durable operation has an invalid lease flag")
            if node_factory is not None:
                node = node_factory(record, _NodeRow(*values))
                if node is None:
                    continue
            else:
                # Public reads return independent dictionaries with every field.
                node = dict(zip(columns, values))
                node["run_id"] = record["run_id"]
                action = node["action"]
                node["action"] = labels.setdefault(action, action)
                version = node["action_version"]
                if version is not None:
                    node["action_version"] = labels.setdefault(version, version)
                status = node["status"]
                node["status"] = labels.setdefault(status, status)
                node["output"] = _read_json(node["output"])
                encoded = node["claims"]
                if encoded != previous_claims:
                    claims = _read_claims(encoded)
                    # A malformed legacy value might contain nested containers.
                    # Share its decoded form only for scalar resource quantities.
                    if all(type(units) is int for units in claims.values()):
                        previous_claims = encoded
                        cached = claims
                    node["claims"] = claims
                else:
                    node["claims"] = cached.copy()
                node["checkpoint"] = _read_json(node["checkpoint"])
                node["lease_active"] = bool(node["lease_active"])
            record["nodes"].append(node)
        for run_id, record in records.items():
            count = (
                sum(record["status_counts"].values())
                if "status_counts" in record
                else len(record["nodes"])
            )
            if count != record["node_count"]:
                raise JournalError(
                    "durable run has missing operation records: " + run_id
                )
        return list(records.values())

    def _recover(
        self, interrupted: Sequence[tuple[str, RunStatus, Dict[str, _RecoveryUpdate]]]
    ) -> None:
        """Commit interrupted runs after the engine validates all leases."""
        if not interrupted:
            return
        with self._transaction() as db:
            for run_id, status, updates in interrupted:
                for previous, update in updates.items():
                    cursor = db.execute(
                        "UPDATE nodes SET status=?, error=?, finished_at=? "
                        "WHERE run_id=? AND status=?",
                        (
                            update.status.value,
                            update.error,
                            update.finished_at,
                            run_id,
                            previous,
                        ),
                    )
                    if cursor.rowcount != update.count:
                        raise JournalError("missing durable operation during recovery")
                cursor = db.execute(
                    "UPDATE runs SET status=?, finished_at=? WHERE run_id=?",
                    (status.value, time.time(), run_id),
                )
                if cursor.rowcount != 1:
                    raise JournalError("missing durable run during recovery")
                self._event(db, run_id, None, "recovered", status.value)
                self._event_counts.pop(run_id, None)

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Read a defensive JSON-compatible record without contacting devices."""
        self._check_open()
        run_id = _name(run_id, "run ID")
        try:
            records = self._read_runs(run_id)
            return records[0] if records else None
        except (sqlite3.Error, ValueError) as exc:
            raise JournalError("cannot read run: " + run_id) from exc

    def events(self, run_id: str, *, after: int = 0) -> list:
        """Read this run's audit events after an exclusive database-wide cursor."""
        self._check_open()
        run_id = _name(run_id, "run ID")
        after = _history_offset(after, "after")
        try:
            # Reuse the requested ID and repeated kind strings across a page.
            rows = self._db.execute(
                "SELECT sequence,node_id,kind,timestamp,detail FROM events "
                "WHERE run_id=? AND sequence>? ORDER BY sequence",
                (run_id, after),
            )
            kinds = {}
            return [
                {
                    "sequence": sequence,
                    "run_id": run_id,
                    "node_id": node_id,
                    "kind": kinds.setdefault(kind, kind),
                    "timestamp": timestamp,
                    "detail": _event_detail(kind, detail),
                }
                for sequence, node_id, kind, timestamp, detail in rows
            ]
        except (sqlite3.Error, ValueError) as exc:
            raise JournalError("cannot read journal events") from exc

    def prune_completed_runs(self, keep_last: int = 1000) -> int:
        """Delete old settled, unkeyed records, preserving all unresolved leases."""
        keep_last = _history_offset(keep_last, "keep_last")
        with self._transaction() as db:
            # Seek unkeyed candidates via the key index instead of materializing
            # every retained ID. An empty partial index rules out all leases.
            cursor = db.execute(
                f"""
                DELETE FROM runs WHERE rowid IN (
                    SELECT rowid FROM runs
                    WHERE idempotency_key IS NULL AND fingerprint IS NULL
                    AND finished_at IS NOT NULL AND run_id IS NOT NULL
                    AND (
                        NOT EXISTS (SELECT 1 FROM nodes WHERE {_TRACKED_NODE})
                        OR NOT EXISTS (
                            SELECT 1 FROM nodes WHERE nodes.run_id=runs.run_id
                            AND {_UNRESOLVED_NODE}
                        )
                    )
                    AND (status<>'needs_attention' OR NOT ({_MISSING_OPERATION}))
                    ORDER BY rowid DESC LIMIT -1 OFFSET ?
                )
                """,
                (keep_last,),
            )
            return cursor.rowcount

    def close(self) -> None:
        """Release ownership after the engine has closed and all workers drained."""
        if self.closed:
            return
        self._check_idle()
        owner = None if self._owner is None else self._owner()
        if owner is not None and (not owner._closed or owner._runs or owner._workers):
            raise JournalInUse("close and drain the engine before closing its journal")
        self._db.close()
        self._event_counts.clear()
        self._db = None
        self._lock.close()
        self._lock = None

    def __enter__(self) -> "SQLiteJournal":
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
