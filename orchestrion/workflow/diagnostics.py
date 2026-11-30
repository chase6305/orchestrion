"""On-demand scheduler diagnostics; no device calls or state transitions."""

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from .model import NodeStatus, ResourceClaim

if TYPE_CHECKING:
    from .engine import WorkflowEngine
    from .run import WorkflowRun


def _owners(
    engine: "WorkflowEngine",
    requested_claims: Optional[Tuple[ResourceClaim, ...]] = None,
) -> Dict[str, list]:
    owners = (
        {name: [] for name in engine._resources}
        if requested_claims is None
        else {claim.resource: [] for claim in requested_claims}
    )
    for operation_id, lease_claims in engine._leases.items():
        for claim in lease_claims:
            resource_owners = owners.get(claim.resource)
            if resource_owners is not None:
                resource_owners.append(
                    {
                        "operation_id": operation_id,
                        "units": claim.units,
                        "quarantined": operation_id in engine._quarantined,
                    }
                )
    return owners


def explain_node(run: "WorkflowRun", node_id: str) -> Dict[str, Any]:
    engine = run._engine
    result = run._results[node_id]
    operation_id = run.operation_id(node_id)
    blockers = []
    if result.status == NodeStatus.PENDING:
        blockers.append(
            {
                "kind": "dependencies",
                "nodes": [
                    dependency
                    for dependency in run._by_id[node_id].dependencies
                    if run._results[dependency].status != NodeStatus.SUCCEEDED
                ],
            }
        )
    elif result.status == NodeStatus.READY:
        if engine._running_count >= engine._max_concurrency:
            blockers.append(
                {
                    "kind": "concurrency",
                    "running": engine._running_count,
                    "limit": engine._max_concurrency,
                }
            )
        claims = run._by_id[node_id].claims
        owners = None
        for claim in claims:
            available = (
                engine._resources[claim.resource].capacity
                - engine._used[claim.resource]
            )
            if available < claim.units:
                if owners is None:
                    owners = _owners(engine, claims)
                blockers.append(
                    {
                        "kind": "resource_capacity",
                        "resource": claim.resource,
                        "required": claim.units,
                        "available": available,
                        "owners": owners[claim.resource],
                    }
                )
            head = engine._resource_waiters[claim.resource].peek()
            if head is not None:
                _, _, ready_node = head
                head_run, head_node = ready_node.run, ready_node.item
                assert head_run is not None and head_node is not None
                if head_run is not run or head_node.node.node_id != node_id:
                    blockers.append(
                        {
                            "kind": "resource_queue",
                            "resource": claim.resource,
                            "ahead": head_run.operation_id(head_node.node.node_id),
                        }
                    )
        if not blockers:
            blockers.append({"kind": "dispatch"})
    elif result.status == NodeStatus.CANCELLING:
        blockers.append(
            {
                "kind": "stop_confirmation",
                "reason": run._contexts[node_id].cancel_reason,
            }
        )
    elif operation_id in engine._quarantined:
        blockers.append({"kind": "quarantine", "operation_id": operation_id})
    context = run._contexts.get(node_id)
    return {
        "run_id": run.run_id,
        "node_id": node_id,
        "action": result.action,
        "status": result.status.value,
        "blockers": blockers,
        "feedback": (
            {"pending": 0, "dropped": result.feedback_dropped}
            if context is None
            else context._feedback_snapshot()
        ),
    }


def scheduler_snapshot(engine: "WorkflowEngine") -> Dict[str, Any]:
    snapshot = engine.resource_snapshot()
    owners = _owners(engine)
    for name, resource in snapshot["resources"].items():
        waiters = engine._resource_waiters[name]
        resource["owners"] = owners[name]
        resource["waiting"] = len(waiters)
        head = waiters.peek()
        if head is None:
            resource["next_operation"] = None
        else:
            _, _, ready_node = head
            head_run, head_node = ready_node.run, ready_node.item
            assert head_run is not None and head_node is not None
            resource["next_operation"] = head_run.operation_id(head_node.node.node_id)
    counts = dict.fromkeys((status.value for status in NodeStatus), 0)
    for run in engine._runs.values():
        for result in run._results.values():
            counts[result.status.value] += 1
    uncertain = {run.run_id for run, _ in engine._quarantined.values()}
    snapshot.update(
        {
            "closed": engine._closed,
            "active_runs": len(engine._runs),
            "max_active_runs": engine._max_active_runs,
            "running_actions": engine._running_count,
            "draining_adapters": len(engine._draining),
            "stop_timeout": engine._stop_timeout,
            "max_concurrency": engine._max_concurrency,
            "max_pending_feedback_per_action": engine._max_pending_feedback,
            "scheduler_error": engine._driver_error,
            "journal_error": engine._journal_error,
            "durable": engine._journal is not None,
            "journal_mode": None
            if engine._journal is None
            else engine._journal.journal_mode,
            "payload_limits": {
                "input_per_node": engine._max_input_bytes,
                "output_per_node": engine._max_output_bytes,
                "feedback_per_report": engine._max_feedback_bytes,
            },
            "nodes": counts,
            "idempotency_keys": {
                "retained": len(engine._submissions),
                "limit": engine._max_idempotency_keys,
                "prunable": sum(
                    run.done and run.run_id not in uncertain
                    for _, run in engine._submissions.values()
                ),
            },
        }
    )
    return snapshot
