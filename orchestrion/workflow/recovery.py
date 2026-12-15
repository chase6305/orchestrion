"""Rebuild retained handles and quarantine before admitting new device commands."""

import time
from collections import deque
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from .compiler import check_claims
from .journal import (
    JournalError,
    _has_reconciliation,
    _NodeRow,
    _read_claims,
    _read_json,
    _RecoveryUpdate,
)
from .model import (
    NodeResult,
    NodeStatus,
    ResourceClaim,
    RunStatus,
    _name,
    _operation_id,
    _run_status,
)
from .run import WorkflowRun, _PendingConfirmations

if TYPE_CHECKING:
    from .engine import WorkflowEngine


_NODE_STATUSES = {status.value: status for status in NodeStatus}
_RUN_STATUSES = {status.value: status for status in RunStatus}


def _durable_status(node: _NodeRow) -> NodeStatus:
    """Validate the recorded state before inferring an interrupted outcome."""
    status = _NODE_STATUSES.get(node.status)
    if status is None:
        raise JournalError("invalid durable operation status")
    active = node.lease_active
    if status in (NodeStatus.RUNNING, NodeStatus.CANCELLING) and not active:
        raise JournalError("dispatched durable operation is missing its lease")
    timestamp = node.reconciled_at
    evidence = node.reconciliation_evidence
    if status == NodeStatus.UNKNOWN and not active:
        if not _has_reconciliation(timestamp, evidence):
            raise JournalError(
                "unknown durable operation has no reconciliation evidence"
            )
    elif timestamp is not None or evidence is not None:
        raise JournalError("durable reconciliation has an inconsistent operation state")
    if active and status not in (
        NodeStatus.RUNNING,
        NodeStatus.CANCELLING,
        NodeStatus.UNKNOWN,
    ):
        raise JournalError("durable lease has an inconsistent operation state")
    return status


class _RestoreNodes:
    """Decode selected rows using caches scoped to this one recovery."""

    def __init__(self) -> None:
        self._labels: Dict[str, str] = {}
        self._previous = "{}"
        self._decoded: dict = {}
        self._claims: Optional[Tuple[ResourceClaim, ...]] = ()

    def __call__(self, record: dict, node: _NodeRow) -> Optional[NodeResult]:
        # Check JSON even for unkeyed work whose payload will not be retained.
        output = _read_json(node.output)
        checkpoint = _read_json(node.checkpoint)
        if self._previous != node.claims:
            self._decoded = _read_claims(node.claims)
            self._previous = node.claims
            self._claims = None
        node_id = _name(node.node_id, "node ID")
        status = _durable_status(node)
        active = node.lease_active
        if active:
            # Adjacent operations may share an immutable claim description.
            # Each operation still gets its own reservation and confirmation.
            if self._claims is None:
                self._claims = tuple(
                    ResourceClaim(name, units) for name, units in self._decoded.items()
                )
            record.setdefault("leases", []).append((node_id, self._claims))
        error = node.error
        finished_at = node.finished_at
        if not status.terminal:
            if record["finished_at"] is not None:
                raise JournalError("finished durable run has an unfinished operation")
            updates = record.setdefault("updates", {})
            update = updates.get(node.status)
            if update is None:
                update = updates[node.status] = _RecoveryUpdate(
                    NodeStatus.UNKNOWN if active else NodeStatus.CANCELLED,
                    "process interrupted; device result requires reconciliation"
                    if active
                    else "process interrupted before dispatch",
                    time.time(),
                )
            update.count += 1
            status = update.status
            error = update.error
            finished_at = update.finished_at
        if "status_counts" in record:
            record["status_counts"][status] += 1
            return None
        action = node.action
        version = node.action_version
        return NodeResult(
            node_id=node_id,
            action=self._labels.setdefault(action, action),
            status=status,
            output=output,
            error=error,
            started_at=node.started_at,
            finished_at=finished_at,
            feedback_dropped=node.feedback_dropped,
            checkpoint=checkpoint,
            action_version=self._labels.setdefault(version, version)
            if version is not None
            else None,
        )


def restore_journal(engine: "WorkflowEngine") -> None:
    journal = engine._journal
    records = deque(journal._load(node_factory=_RestoreNodes()))
    used = dict.fromkeys(engine._resources, 0)
    interrupted = []
    for record in records:
        run_status = _RUN_STATUSES.get(record["status"])
        if run_status is None:
            raise JournalError("invalid durable run status")
        statuses = (
            record["status_counts"]
            if "status_counts" in record
            else {node.status for node in record["nodes"]}
        )
        outcome = _run_status(statuses)
        if record["finished_at"] is None:
            interrupted.append((record["run_id"], outcome, record.pop("updates", {})))
        elif run_status != outcome:
            raise JournalError("durable run outcome disagrees with its operations")
        record["status"] = outcome
        for _, claims in record.get("leases", ()):
            check_claims(claims, engine._resources)
            for claim in claims:
                used[claim.resource] += claim.units
    for name, units in used.items():
        if units > engine._resources[name].capacity:
            raise ValueError("recovered leases exceed resource capacity: " + name)
    # Do not mutate the database until every unresolved claim is feasible.
    journal._recover(interrupted)
    interrupted.clear()
    submissions, leases, quarantined = {}, {}, {}
    protected_keys = 0
    while records:
        record = records.popleft()
        operations = record.get("leases", ())
        run = None
        if record["idempotency_key"] is not None:
            run = WorkflowRun._restore(engine, record)
            submissions[run.idempotency_key] = (record["fingerprint"], run)
            if operations:
                protected_keys += 1
        if not operations:
            continue
        owner = (
            _PendingConfirmations(record["run_id"], len(operations))
            if run is None
            else run._hold_operations(len(operations))
        )
        for node_id, claims in operations:
            operation_id = _operation_id(owner.run_id, node_id)
            leases[operation_id] = claims
            quarantined[operation_id] = (owner, node_id)
    # Admission stays closed until these complete maps have been published.
    engine._submissions = submissions
    engine._prune_queue.extend(submissions)
    engine._protected_key_count = protected_keys
    engine._leases = leases
    engine._quarantined = quarantined
    engine._used = used
