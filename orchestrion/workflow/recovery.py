"""Rebuild retained handles and quarantine before admitting new device commands."""

import time
from collections import deque
from typing import TYPE_CHECKING, Optional

from .compiler import check_claims
from .journal import JournalError, _has_reconciliation, _RecoveryUpdate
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


def _restore_node(record: dict, node: dict) -> Optional[NodeResult]:
    """Validate every row. Only retained handles need complete result objects."""
    _name(node["node_id"], "node ID")
    status = NodeStatus(node["status"])
    active = node["lease_active"]
    interrupted = not status.terminal
    if record["finished_at"] is not None and interrupted:
        raise JournalError("finished durable run has an unfinished operation")
    if status in (NodeStatus.RUNNING, NodeStatus.CANCELLING) and not active:
        raise JournalError("dispatched durable operation is missing its lease")
    timestamp = node["reconciled_at"]
    evidence = node["reconciliation_evidence"]
    if status == NodeStatus.UNKNOWN and not active:
        if not _has_reconciliation(timestamp, evidence):
            raise JournalError("unknown durable operation has no reconciliation evidence")
    elif timestamp is not None or evidence is not None:
        raise JournalError("durable reconciliation has an inconsistent operation state")
    if active:
        if status not in (NodeStatus.RUNNING, NodeStatus.CANCELLING, NodeStatus.UNKNOWN):
            raise JournalError("durable lease has an inconsistent operation state")
        claims = tuple(
            ResourceClaim(name, units) for name, units in node["claims"].items()
        )
        record.setdefault("leases", []).append((node["node_id"], claims))
    if interrupted:
        updates = record.setdefault("updates", {})
        previous = node["status"]
        update = updates.get(previous)
        if update is None:
            update = updates[previous] = _RecoveryUpdate(
                NodeStatus.UNKNOWN if active else NodeStatus.CANCELLED,
                "process interrupted; device result requires reconciliation"
                if active
                else "process interrupted before dispatch",
                time.time(),
            )
        update.count += 1
        status = update.status
        node["error"] = update.error
        node["finished_at"] = update.finished_at
    if "status_counts" in record:
        record["status_counts"][status] += 1
        return None
    return NodeResult(
        node_id=node["node_id"],
        action=node["action"],
        status=status,
        output=node["output"],
        error=node["error"],
        started_at=node["started_at"],
        finished_at=node["finished_at"],
        feedback_dropped=node["feedback_dropped"],
        checkpoint=node["checkpoint"],
        action_version=node["action_version"],
    )


def restore_journal(engine: "WorkflowEngine") -> None:
    journal = engine._journal
    records = deque(journal._load(node_factory=_restore_node))
    used = dict.fromkeys(engine._resources, 0)
    interrupted = []
    for record in records:
        run_status = RunStatus(record["status"])
        statuses = (
            set(record["status_counts"])
            if "status_counts" in record
            else {node.status for node in record["nodes"]}
        )
        outcome = _run_status(statuses)
        if record["finished_at"] is None:
            record["status"] = outcome.value
            interrupted.append((record["run_id"], outcome, record.pop("updates", {})))
        elif run_status != outcome:
            raise JournalError("durable run outcome disagrees with its operations")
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
    # Publish the fully reconstructed ownership map as one event-loop turn.
    engine._submissions.update(submissions)
    engine._protected_key_count = protected_keys
    engine._leases.update(leases)
    engine._quarantined.update(quarantined)
    engine._used.update(used)
