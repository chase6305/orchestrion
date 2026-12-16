"""Event-driven, single-event-loop execution with engine-wide resource ownership."""

import asyncio
import copy
import heapq
import inspect
import sys
import time
import weakref
from collections import OrderedDict, deque
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from itertools import islice
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from orchestrion.schema import CommandValidationError
from orchestrion.utils.errors import exception_description as _error_text
from orchestrion.utils.errors import exception_message
from orchestrion.utils.logger import log_error

from .actions import Action, ActionContext
from .async_tools import find_task_owner
from .compiler import (
    CompiledNode,
    WorkflowSettings,
    check_claims,
    compile_workflow,
    describe_inputs,
    merge_claims,
    resolve_inputs,
    submission_fingerprint,
)
from .diagnostics import scheduler_snapshot
from .dispatch import DispatchBarrier
from .journal import (
    JournalError,
    JournalInUse,
    SQLiteJournal,
    _check_journal_text,
    _journal_diagnostic,
)
from .model import (
    ActionCancelled,
    ActionOutcome,
    ExecutionUncertain,
    FailurePolicy,
    NodeResult,
    NodeStatus,
    Resource,
    ResourceClaim,
    RunStatus,
    Workflow,
    _copy_payload,
    _name,
    _nonnegative_int,
    _positive_int,
    _run_status,
    _snapshot,
    _timeout,
)
from .ready_queue import ReadyEntry, ReadyNode, ReadyQueue
from .recovery import restore_journal
from .run import WorkflowRun, _PendingConfirmations

# Limit one synchronous scheduling turn even when eager adapters finish inline.
_DISPATCH_BATCH_SIZE = 128

_current_execution: ContextVar = ContextVar(
    "orchestrion_workflow_execution", default=()
)


class WorkflowEngine:
    """Coordinate heterogeneous actions without a privileged main robot.

    Use from one asyncio event loop. All plans share capacities within this engine.
    Handlers must be asynchronous and must confirm termination before completing;
    wrap blocking calls in BlockingAction. This is not a real-time controller or
    a distributed lock service. A closed engine cannot be restarted.
    """

    def __init__(
        self,
        actions: Iterable[Action],
        resources: Iterable[Resource] = (),
        *,
        max_concurrency: int = 32,
        max_active_runs: int = 128,
        max_nodes_per_run: int = 10000,
        max_events_per_run: int = 1000,
        max_idempotency_keys: int = 1024,
        max_pending_feedback_per_action: int = 128,
        journal: Optional[SQLiteJournal] = None,
        stop_timeout: Optional[float] = None,
        max_input_bytes_per_node: Optional[int] = None,
        max_output_bytes_per_node: Optional[int] = None,
        max_feedback_bytes_per_report: Optional[int] = None,
    ) -> None:
        self._stop_timeout = _timeout(stop_timeout)
        self._stop_timers = {}
        self._draining = set()
        for label, limit in (
            ("max_input_bytes_per_node", max_input_bytes_per_node),
            ("max_output_bytes_per_node", max_output_bytes_per_node),
            ("max_feedback_bytes_per_report", max_feedback_bytes_per_report),
        ):
            if limit is not None:
                _positive_int(limit, label)
        self._max_input_bytes = (
            None
            if max_input_bytes_per_node is None
            else int.__int__(max_input_bytes_per_node)
        )
        self._max_output_bytes = (
            None
            if max_output_bytes_per_node is None
            else int.__int__(max_output_bytes_per_node)
        )
        self._max_feedback_bytes = (
            None
            if max_feedback_bytes_per_report is None
            else int.__int__(max_feedback_bytes_per_report)
        )
        for label, value in (
            ("max_concurrency", max_concurrency),
            ("max_active_runs", max_active_runs),
            ("max_nodes_per_run", max_nodes_per_run),
            ("max_events_per_run", max_events_per_run),
            ("max_idempotency_keys", max_idempotency_keys),
            ("max_pending_feedback_per_action", max_pending_feedback_per_action),
        ):
            _positive_int(value, label)
        self._resources: Dict[str, Resource] = {}
        for resource in resources:
            if not isinstance(resource, Resource):
                raise TypeError("resources must contain Resource objects")
            if type(resource) is not Resource:
                resource = Resource(resource.name, resource.capacity)
            if resource.name in self._resources:
                raise ValueError("duplicate resource: " + resource.name)
            self._resources[resource.name] = resource
        self._actions: Dict[str, Action] = {}
        for action in actions:
            if not isinstance(action, Action):
                raise TypeError("actions must contain Action objects")
            name = _name(action.name, "action name")
            if name in self._actions:
                raise ValueError("duplicate action: " + name)
            claims = merge_claims(action.claims)
            check_claims(claims, self._resources)
            # Keep the handler paired with its version and checked claims even
            # if a subclass reads these fields from live SDK configuration.
            self._actions[name] = Action(
                name,
                action.handler,
                version=action.version,
                claims=claims,
                input_schema=copy.deepcopy(action.input_schema),
                output_schema=copy.deepcopy(action.output_schema),
            )
        self._max_concurrency = int.__int__(max_concurrency)
        self._max_active_runs = int.__int__(max_active_runs)
        self._max_nodes = int.__int__(max_nodes_per_run)
        # deque(maxlen=...) accepts only platform-sized sequence lengths.
        self._max_events = min(int.__int__(max_events_per_run), sys.maxsize)
        self._max_idempotency_keys = int.__int__(max_idempotency_keys)
        self._max_pending_feedback = int.__int__(max_pending_feedback_per_action)
        self._submissions: Dict[str, Tuple[str, WorkflowRun]] = {}
        # Count each keyed run once until both completion and final confirmation.
        self._protected_key_count = 0
        self._prune_queue = deque()
        self._skipped_keys: Dict[str, int] = {}
        self._skip_sequence = 0
        self._released_keys: List[Tuple[int, str]] = []
        self._used = dict.fromkeys(self._resources, 0)
        self._leases: Dict[str, Tuple[ResourceClaim, ...]] = {}
        self._quarantined: Dict[str, Tuple[_PendingConfirmations, str]] = {}
        self._runs: Dict[str, WorkflowRun] = {}
        self._finished_runs: OrderedDict[str, RunStatus] = OrderedDict()
        self._workers = set()
        self._running_count = 0
        self._ready_sequence = 0
        self._ready_heap = ReadyQueue()
        self._resource_waiters = {
            name: ReadyQueue() for name in self._resources
        }
        self._loop = None
        self._wake = None
        self._idle = None
        self._workers_drained = None
        self._driver = None
        self._starting_driver = False
        self._driver_error: Optional[str] = None
        self._closed = False
        if journal is not None and not isinstance(journal, SQLiteJournal):
            raise TypeError("journal must be SQLiteJournal or None")
        self._journal = journal
        self._dispatch_barrier = None if journal is None else DispatchBarrier(self)
        self._pending_results: Optional[Tuple[str, List[NodeResult]]] = None
        self._deferred_stops = None
        self._journal_error: Optional[str] = None
        self._journal_loaded = False
        if journal is not None:
            journal._bind(self)

    def _check_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
            self._wake = asyncio.Event()
            self._idle = asyncio.Event()
            self._idle.set()
            self._workers_drained = asyncio.Event()
            self._workers_drained.set()
            try:
                self._restore_journal()
            except (Exception, asyncio.CancelledError) as exc:
                self._closed = True
                self._journal_error = _error_text(exc)
                raise
        elif self._loop is not loop:
            raise RuntimeError(
                "WorkflowEngine must be used from its original event loop"
            )

    def _restore_journal(self) -> None:
        if self._journal is None or self._journal_loaded:
            return
        restore_journal(self)
        self._journal_loaded = True

    def _record_journal(self, method: str, *args, strict: bool = False) -> None:
        if self._journal is None:
            return
        if strict:
            # Reject a reentrant caller before flushing or recording a failure
            # against the healthy write already in progress.
            self._journal._check_idle()
        if self._pending_results is not None:
            self._flush_results()
        self._write_journal(method, *args, strict=strict)

    def _write_journal(self, method: str, *args, strict: bool = False) -> None:
        if self._journal_error is not None:
            if strict:
                raise JournalError(self._journal_error)
            return
        try:
            getattr(self._journal, method)(*args)
        except (Exception, asyncio.CancelledError) as exc:
            self._journal_error = _error_text(exc)
            self._closed = True
            self._clear_ready_queues()
            # Defer stop transitions until the current accounting update ends.
            self._loop.call_soon(self._stop_after_journal_failure)
            if strict:
                raise JournalError(self._journal_error) from exc

    def _stop_after_journal_failure(self) -> None:
        for run in tuple(self._runs.values()):
            self._stop_run(run, "journal_failed")
        self._wake.set()

    def _checkpoint_node(self, run: WorkflowRun, node_id: str, data: Any) -> None:
        self._record_journal("_checkpoint", run.run_id, node_id, data, strict=True)
        run._results[node_id] = replace(run._results[node_id], checkpoint=data)
        run._emit(node_id, "checkpoint", data)

    def _check_external_wait(self) -> None:
        for engine_ref, context_ref in _current_execution.get():
            context = context_ref()
            if (
                engine_ref() is self
                and context is not None
                and (context._active or context.operation_id in self._draining)
            ):
                raise RuntimeError(
                    "actions cannot wait on or close their own WorkflowEngine; "
                    "express ordering with workflow dependencies"
                )

    def _spawn(self, coroutine):
        try:
            return self._loop.create_task(coroutine)
        except BaseException as exc:
            if isinstance(exc, (Exception, asyncio.CancelledError)):
                owner = find_task_owner(coroutine)
                completed = inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
                if owner is not None or completed:
                    # Instrumentation can fail after the task was created. Keep
                    # that real owner in accounting instead of closing its frame.
                    log_error(
                        "Task factory failed after scheduling began: %s",
                        _error_text(exc),
                    )
                    if isinstance(exc, asyncio.CancelledError):
                        if owner is not None:
                            owner.cancel()
                        self._fail_scheduler(
                            "CancelledError: task creation interrupted"
                        )
                    if owner is not None:
                        return owner
                    # Eager execution can finish before the factory throws. Its
                    # frame has exited, but completion accounting must still run
                    # (for example, to retire an expired stop budget's drainer).
                    finished = self._loop.create_future()
                    finished.set_result(None)
                    return finished
            coroutine.close()
            raise

    def _driver_done(self, driver: asyncio.Future) -> None:
        exception = None if driver.cancelled() else driver.exception()
        if driver is not self._driver or self._driver_error is not None:
            return
        if not driver.cancelled() and exception is None and not self._runs:
            return
        if driver.cancelled():
            error = "CancelledError: workflow scheduler interrupted"
        elif exception is not None:
            error = _error_text(exception)
        else:
            error = "RuntimeError: workflow scheduler exited with active runs"
        self._fail_scheduler(error)

    def _fail_scheduler(self, error: str) -> None:
        """Stop admission while independently owned actions finish their cleanup."""
        if self._driver_error is not None:
            return
        self._driver_error = error
        self._closed = True
        self._flush_results()
        self._clear_ready_queues()
        for run in tuple(self._runs.values()):
            self._stop_run(run, "scheduler_failed")
            for node_id, context in tuple(run._contexts.items()):
                if (
                    not context._handler_started
                    and not run._results[node_id].status.terminal
                ):
                    # Failure between reservation and task startup may leave no
                    # worker to acknowledge cancellation. No adapter was entered;
                    # any already queued worker sees the cancellation before I/O.
                    self._settle(
                        run,
                        run._by_id[node_id],
                        context,
                        NodeStatus.FAILED,
                        error="scheduler_failed",
                    )
            if not run.done and run._unfinished == 0:
                self._finish_run(run)
        log_error("Workflow scheduler failed: %s", error)

    def _check_driver(self) -> None:
        # Eager factories can enter adapters before the new driver is assigned.
        # During that interval the reference may still denote the previous run.
        if (
            not self._starting_driver
            and self._driver is not None
            and self._driver.done()
        ):
            self._driver_done(self._driver)

    def _needs_driver(self) -> bool:
        return not self._starting_driver and (
            self._driver is None or self._driver.done()
        )

    def _check_admission_open(self) -> None:
        self._check_driver()
        if self._closed:
            raise RuntimeError("WorkflowEngine is closed")
        # A SQLite callback can reenter submit() on the owning loop before
        # recovery has published previous keys and reserved their resources.
        if self._journal is not None:
            if not self._journal_loaded:
                raise RuntimeError("journal recovery is in progress")
            self._journal._check_idle()

    def _check_admission(
        self, key: Optional[str] = None, fingerprint: Optional[str] = None
    ) -> Optional[WorkflowRun]:
        """Return a replay or check capacity after any reentrant cleanup."""
        self._check_admission_open()
        if len(self._runs) >= self._max_active_runs and key not in self._submissions:
            # Retiring SDK inputs can close the engine or submit the same key.
            self._finish_completed_runs()
            self._check_admission_open()
        if key is not None:
            retained = self._submissions.get(key)
            if retained is not None:
                if retained[0] != fingerprint:
                    raise ValueError(
                        "idempotency_key already belongs to a different workflow"
                    )
                return retained[1]
            if len(self._submissions) >= self._max_idempotency_keys:
                raise RuntimeError(
                    "max_idempotency_keys reached; explicitly prune completed keys"
                )
        if len(self._runs) >= self._max_active_runs:
            raise RuntimeError(
                "max_active_runs reached; wait for an active run to finish"
            )
        return None

    def describe(self) -> Dict[str, Any]:
        """Return a side-effect-free capability catalog for planners and tooling."""
        return {
            "resources": {
                name: {"capacity": item.capacity}
                for name, item in self._resources.items()
            },
            "actions": {
                name: {
                    "version": action.version,
                    "claims": {claim.resource: claim.units for claim in action.claims},
                    "input_schema": action.input_schema.describe()
                    if action.input_schema
                    else None,
                    "output_schema": action.output_schema.describe()
                    if action.output_schema
                    else None,
                }
                for name, action in self._actions.items()
            },
        }

    def _compile(self, workflow: Workflow) -> Tuple[CompiledNode, ...]:
        compiled = compile_workflow(
            workflow,
            self._actions,
            self._resources,
            self._max_nodes,
            self._max_input_bytes,
        )
        if self._journal is not None:
            for item in compiled:
                _check_journal_text(item.node_id, "node ID")
                _check_journal_text(item.action, "action name")
                if item.action_version is not None:
                    _check_journal_text(item.action_version, "action version")
        return compiled

    def _prepare(self, workflow: Workflow) -> Tuple[Workflow, Tuple[CompiledNode, ...]]:
        """Read subclass fields once for validation, identity and scheduling."""
        if type(workflow) is not Workflow and isinstance(workflow, Workflow):
            # A computed node sequence can grow between the count and iteration.
            # Capture at most one extra node so compilation can report overflow.
            limit = min(self._max_nodes + 1, sys.maxsize)
            nodes = tuple(islice(workflow.nodes, limit))
            workflow = Workflow(nodes, workflow.failure_policy, workflow.timeout)
        return workflow, self._compile(workflow)

    def validate(self, workflow: Workflow) -> Dict[str, Any]:
        """Compile a proposal without starting actions; return its normalized graph."""
        workflow, compiled = self._prepare(workflow)
        return {
            "failure_policy": workflow.failure_policy.value,
            "timeout": workflow.timeout,
            "nodes": [
                {
                    "node_id": item.node_id,
                    "action": item.action,
                    "action_version": item.action_version,
                    "inputs": describe_inputs(item.inputs),
                    "after": list(item.dependencies),
                    "claims": {claim.resource: claim.units for claim in item.claims},
                    "priority": item.priority,
                    "timeout": item.timeout,
                    "stop_timeout": item.stop_timeout,
                }
                for item in compiled
            ],
        }

    def submit(
        self, workflow: Workflow, *, idempotency_key: Optional[str] = None
    ) -> WorkflowRun:
        """Validate and admit a graph, or return its retained identical submission.

        Keys belong to this engine and are never evicted automatically. Reusing a
        key with a changed execution snapshot raises ValueError before device I/O.
        """
        self._check_loop()
        # A completed task's callback may still be queued. Observe failure before
        # admitting another command or replacing the driver reference.
        if idempotency_key is not None:
            self._check_admission_open()
            idempotency_key = _name(idempotency_key, "idempotency_key")
            if self._journal is not None:
                _check_journal_text(idempotency_key, "idempotency_key")
        else:
            self._check_admission()
        workflow, compiled = self._prepare(workflow)
        return self._admit(workflow, compiled, idempotency_key)

    def _admit(
        self,
        workflow: Union[Workflow, WorkflowSettings],
        compiled: Tuple[CompiledNode, ...],
        idempotency_key: Optional[str] = None,
    ) -> WorkflowRun:
        """Start an already checked plan on this engine's loop."""
        fingerprint = (
            submission_fingerprint(workflow, compiled)
            if idempotency_key is not None
            else None
        )
        # Validators can submit work. Avoid building a second handle on replay.
        replay = self._check_admission(idempotency_key, fingerprint)
        if replay is not None:
            return replay
        run = WorkflowRun(self, workflow, compiled, idempotency_key)
        # The loop's future factory can also reenter submit() during construction.
        replay = self._check_admission(idempotency_key, fingerprint)
        if replay is not None:
            return replay
        self._record_journal("_admit", run, compiled, fingerprint, strict=True)
        self._runs[run.run_id] = run
        self._idle.clear()
        if idempotency_key is not None:
            self._submissions[idempotency_key] = (fingerprint, run)
            self._protected_key_count += 1
            self._prune_queue.append(idempotency_key)
        try:
            for item in compiled:
                if not item.dependencies:
                    self._make_ready(run, item)
            if run._deadline is not None:
                run._deadline_timer = self._loop.call_at(
                    run._deadline, self._expire_run, run
                )
            if self._needs_driver():
                self._starting_driver = True
                try:
                    self._driver = self._spawn(self._schedule())
                finally:
                    self._starting_driver = False
                self._driver.add_done_callback(self._driver_done)
        except BaseException as exc:
            if isinstance(exc, (Exception, asyncio.CancelledError)) and (
                run.done or run._contexts or run._unfinished < len(run._results)
            ):
                # An eager factory may run the driver before throwing. Existing
                # reservations or results belong to an accepted operation; its
                # key must not be reused while cleanup can still be active.
                error = (
                    "scheduler startup failed after work was reserved: "
                    + _error_text(exc)
                )
                if self._runs:
                    self._fail_scheduler(error)
                else:
                    log_error("%s", error)
                return run
            try:
                self._stop_run(run, "scheduler_start_failed")
                self._finish_run(run)
                if idempotency_key is not None:
                    self._discard_rejected_key(idempotency_key)
            finally:
                # A task factory can submit other runs before rejecting the
                # driver they rely on. Their callers still need a result.
                if self._runs and self._needs_driver():
                    self._fail_scheduler("scheduler startup failed with pending runs")
            raise
        self._wake.set()
        return run

    def get_run_by_key(self, idempotency_key: str) -> Optional[WorkflowRun]:
        """Look up a retained run, including after the engine has closed."""
        self._check_loop()
        idempotency_key = _name(idempotency_key, "idempotency_key")
        retained = self._submissions.get(idempotency_key)
        return None if retained is None else retained[1]

    @property
    def _prunable_key_count(self) -> int:
        return len(self._submissions) - self._protected_key_count

    def _discard_rejected_key(self, key: str) -> None:
        self._record_journal("_prune_keys", (key,), strict=True)
        del self._submissions[key]
        try:
            self._prune_queue.remove(key)
        except ValueError:
            # A startup callback may have pruned past this run before its
            # rejection made it eligible. Remove it from the released keys.
            for index, (_, candidate) in enumerate(self._released_keys):
                if candidate == key:
                    self._released_keys.pop(index)
                    heapq.heapify(self._released_keys)
                    return
            raise

    def _allow_key_pruning(self, run: WorkflowRun) -> None:
        # Completing the waiter can synchronously confirm the last operation
        # and even reuse this key. Count each handle at most once.
        if run._key_released:
            return
        run._key_released = True
        self._protected_key_count -= 1
        # A skipped key predates every queued key. Restore only this one,
        # ordered by submission even if confirmations arrive out of order.
        key = run.idempotency_key
        order = self._skipped_keys.pop(key, None)
        if order is not None:
            heapq.heappush(self._released_keys, (order, key))

    def prune_idempotency_keys(self, keep_last: int = 1000) -> int:
        """Forget old settled submissions, explicitly allowing those keys to run again.

        Retain the newest keep_last eligible keys by submission order. Active runs
        and runs with unreconciled UNKNOWN operations cannot be pruned. Existing
        run handles remain valid. With a journal, key removal is committed before
        it is forgotten in memory; unkeyed audit records can be pruned separately.
        """
        self._check_loop()
        keep_last = _nonnegative_int(keep_last, "keep_last")
        eligible = self._prunable_key_count
        count = eligible - keep_last
        if count <= 0:
            return 0
        # Detach the entire committed batch before releasing handles. Cleanup
        # callbacks may immediately reuse the keys.
        queue = self._prune_queue
        released = self._released_keys
        all_queued_eligible = len(queue) + len(released) == eligible
        if all_queued_eligible and not released:
            # All protected keys are already in the skipped prefix.
            if self._journal is not None:
                keys = (queue[0],) if count == 1 else tuple(islice(queue, count))
                self._record_journal("_prune_keys", keys, strict=True)
            retired = [self._submissions.pop(queue.popleft()) for _ in range(count)]
            return len(retired)
        # Each key leaves the queue exactly once. When a protected key
        # becomes eligible later, its original position wins over this queue.
        older = min(count, len(released))
        queued = count - older
        if all_queued_eligible and self._journal is None:
            # No write can reject this batch. Retire the older releases and
            # the queue prefix directly, keeping both sets of handles alive.
            retired = [
                self._submissions.pop(heapq.heappop(released)[1])
                for _ in range(older)
            ]
            for _ in range(queued):
                retired.append(self._submissions.pop(queue.popleft()))
            return len(retired)
        removed = []
        skipped = []
        if queued and all_queued_eligible:
            removed.extend(islice(queue, queued))
        elif queued:
            for key in queue:
                if self._submissions[key][1]._key_prunable:
                    removed.append(key)
                    if len(removed) == queued:
                        break
                else:
                    skipped.append(key)
        # Stage older releases in submission order. A rejected journal write
        # must leave these candidates available to the next pruning call.
        selected = []
        try:
            for _ in range(older):
                selected.append(heapq.heappop(released))
            if selected:
                removed = [key for _, key in selected] + removed
            self._record_journal("_prune_keys", removed, strict=True)
        except BaseException:
            for item in selected:
                heapq.heappush(released, item)
            raise
        for _ in range(queued + len(skipped)):
            queue.popleft()
        for key in skipped:
            self._skipped_keys[key] = self._skip_sequence
            self._skip_sequence += 1
        retired = [self._submissions.pop(key) for key in removed]
        return len(retired)

    def scheduler_snapshot(self) -> Dict[str, Any]:
        """Read JSON-compatible counts, resource owners/queues and key retention.

        This scans current records on demand and does not poll any device. Counts
        describe active runs; completed UNKNOWN leases remain visible separately.
        """
        self._check_loop()
        return scheduler_snapshot(self)

    def resource_snapshot(self) -> Dict[str, Any]:
        """Expose occupied capacity and unresolved operations, including completed runs."""
        recovery_pending = self._journal is not None and not self._journal_loaded
        return {
            "recovery_pending": recovery_pending,
            "resources": {
                name: {
                    "capacity": resource.capacity,
                    "used": None if recovery_pending else self._used[name],
                }
                for name, resource in self._resources.items()
            },
            "quarantined": {
                operation: {
                    "run_id": owner.run_id,
                    "node_id": node_id,
                    "claims": {
                        claim.resource: claim.units for claim in self._leases[operation]
                    },
                }
                for operation, (owner, node_id) in self._quarantined.items()
            },
        }

    def confirm_quiescent(self, operation_id: str, *, evidence: str) -> None:
        """Release an UNKNOWN operation after external verification that it stopped.

        The caller is responsible for trustworthy device/operator evidence. This
        never resends a command or changes its historical UNKNOWN outcome.
        """
        self._check_loop()
        evidence = _name(evidence, "quiescence evidence")
        if self._journal is not None:
            _check_journal_text(evidence, "quiescence evidence")
        if type(operation_id) is not str:
            if not isinstance(operation_id, str):
                raise KeyError(operation_id)
            operation_id = str.__str__(operation_id)
        owner, node_id = self._quarantined[operation_id]
        if operation_id in self._draining:
            raise RuntimeError(
                "adapter is still draining; cannot release its resources"
            )
        run = owner.handle()
        if self._journal is not None:
            # Evicting feedback can reenter here before _complete_node writes
            # UNKNOWN and any skipped successors. The context stays attached
            # through that commit, even if every node is already terminal.
            if run is not None and node_id in run._contexts:
                raise JournalInUse("operation outcome is still being recorded")
            last = owner.remaining == 1 and (run is None or not run._unfinished)
            self._record_journal(
                "_reconcile", owner.run_id, node_id, evidence, last, strict=True
            )
        del self._quarantined[operation_id]
        owner.remaining -= 1
        if not owner.remaining and run is not None:
            run._confirmations = None
            if run.idempotency_key is not None and run.done:
                self._allow_key_pruning(run)
        self._release(operation_id)
        if run is not None:
            run._emit(node_id, "reconciled", {"evidence": evidence})
        self._wake.set()

    async def aclose(self, timeout: Optional[float] = None) -> None:
        """Stop admission and drain actions; timeout does not release active claims.

        The timeout bounds the wait after stop requests have been issued.
        May be called again after timeout. Uncertain operations remain quarantined
        and must be reconciled externally even after this method returns.
        """
        self._check_loop()
        timeout = _timeout(timeout)
        self._check_external_wait()
        self._check_driver()
        self._closed = True
        self._clear_ready_queues()
        for run in tuple(self._runs.values()):
            run.cancel()

        # Only this notification wait is cancelled on timeout or caller exit.
        # Workers can still drain after an interrupted scheduler has terminated.
        async def drain():
            await self._idle.wait()
            await self._workers_drained.wait()

        if timeout is None:
            await drain()
        else:
            await asyncio.wait_for(drain(), timeout)

    async def __aenter__(self) -> "WorkflowEngine":
        self._check_loop()
        if self._closed:
            raise RuntimeError("WorkflowEngine is closed")
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.aclose()

    def _stop_node(
        self, run: WorkflowRun, node_id: str, reason: str, *, settlements=None
    ) -> None:
        result = run._results[node_id]
        if result.status.terminal:
            return
        context = run._contexts.get(node_id)
        if context is None:
            status = {
                "upstream_failure": NodeStatus.SKIPPED,
                "workflow_timeout": NodeStatus.TIMED_OUT,
                "scheduler_failed": NodeStatus.FAILED,
                "journal_failed": NodeStatus.FAILED,
            }.get(reason, NodeStatus.CANCELLED)
            # A whole-run stop assigns its own cause to every unstarted node;
            # graph traversal must not make outcomes depend on declaration order.
            self._complete_node(
                run,
                node_id,
                status,
                propagate=False,
                error=reason,
                settlements=settlements,
            )
        else:
            context._request_cancel(reason)
        self._wake.set()

    def _context_cancelled(
        self, run: WorkflowRun, node_id: str, context: ActionContext, reason: str
    ) -> None:
        """Arm the same stop budget for engine and adapter interruption requests."""
        if run._results[node_id].status.terminal:
            return
        run._transition(node_id, NodeStatus.CANCELLING, error=reason)
        budget = run._by_id[node_id].stop_timeout
        if budget is None:
            budget = self._stop_timeout
        if budget is not None:
            context._stop_deadline = self._loop.time() + budget
            self._stop_timers[context.operation_id] = self._loop.call_at(
                context._stop_deadline, self._stop_confirmation_expired,
                run, node_id, context,
            )
        self._wake.set()

    def _stop_confirmation_expired(
        self, run: WorkflowRun, node_id: str, context: ActionContext
    ) -> None:
        if run._results[node_id].status.terminal:
            return
        if not context._handler_started:
            self._settle(run, run._by_id[node_id], context, NodeStatus.CANCELLED)
            return
        self._draining.add(context.operation_id)
        self._settle(
            run,
            run._by_id[node_id],
            context,
            NodeStatus.UNKNOWN,
            error="stop confirmation deadline expired; adapter may still be active",
            draining=True,
        )

    def _stop_run(self, run: WorkflowRun, reason: str) -> None:
        if run._deadline_timer is not None:
            run._deadline_timer.cancel()
        run._status = RunStatus.CANCELLING
        settlements = [] if self._journal is not None else None
        wake_queues = self._discard_ready_nodes(run)
        for node_id in run._results:
            self._stop_node(run, node_id, reason, settlements=settlements)
        if settlements:
            if self._journal._writing:
                # A callback can cancel during dispatch or checkpoint commit.
                # Stop immediately, but record unstarted nodes after the write.
                if self._deferred_stops is None:
                    self._deferred_stops = deque()
                self._deferred_stops.append((run, settlements))
            else:
                self._record_settlements(run, settlements)
        if not self._closed:
            for queue in wake_queues:
                self._wake_waiter(queue)
        self._wake.set()

    def _discard_ready_nodes(self, run: WorkflowRun) -> List[ReadyQueue]:
        if self._closed:
            # Shutdown already clears all queues together.
            run._ready_entries.clear()
            return []
        # Resolve affected queues before invalidating any shared entries. A
        # partial admission may have inserted only the first resource claims.
        removed: Dict[ReadyQueue, int] = {}
        for _, _, ready_node in run._ready_entries.values():
            item = ready_node.item
            assert item is not None
            for claim in item.claims[: ready_node.resource_count]:
                queue = self._resource_waiters[claim.resource]
                removed[queue] = removed.get(queue, 0) + 1
            if ready_node.dispatch_queued:
                removed[self._ready_heap] = removed.get(self._ready_heap, 0) + 1
        for _, _, ready_node in run._ready_entries.values():
            ready_node.retire()
        run._ready_entries.clear()
        wake_queues = []
        for queue, count in removed.items():
            if queue.remove_retired(count) and queue is not self._ready_heap:
                wake_queues.append(queue)
        return wake_queues

    def _expire_run(self, run: WorkflowRun) -> None:
        if (
            run.done
            or not run._unfinished
            or run._deadline_expired
            or run._cancelled
            or run._failed_fast
        ):
            return
        run._deadline_expired = True
        self._stop_run(run, "workflow_timeout")

    def _expire_node(self, run: WorkflowRun, node_id: str) -> None:
        if run._results[node_id].status.terminal:
            return
        context = run._contexts[node_id]
        if context.cancel_requested:
            return
        self._stop_node(run, node_id, "timeout")
        if run._policy == FailurePolicy.FAIL_FAST and not run._failed_fast:
            run._failed_fast = True
            self._stop_run(run, "upstream_failure")

    def _check_run_deadline(self, run: WorkflowRun) -> None:
        if run._deadline is not None and self._loop.time() >= run._deadline:
            self._expire_run(run)

    def _release(self, operation_id: str) -> None:
        claims = self._leases.pop(operation_id)
        # A waiter can claim several resources. Return all units before
        # checking any queue head against the new capacities.
        for claim in claims:
            self._used[claim.resource] -= claim.units
        for claim in claims:
            self._wake_waiter(self._resource_waiters[claim.resource])

    def _can_start(self, entry: ReadyEntry) -> bool:
        item = entry[2].item
        assert item is not None
        for claim in item.claims:
            name = claim.resource
            if self._resource_waiters[name].peek() is not entry:
                return False
            if self._used[name] + claim.units > self._resources[name].capacity:
                return False
        return True

    def _queue_candidate(self, entry: ReadyEntry) -> None:
        ready_node = entry[2]
        if not ready_node.dispatch_queued and self._can_start(entry):
            self._ready_heap.push(entry)
            ready_node.dispatch_queued = True

    def _wake_waiter(self, queue: ReadyQueue) -> None:
        entry = queue.peek()
        if entry is not None and self._driver_error is None:
            self._queue_candidate(entry)

    def _make_ready(self, run: WorkflowRun, item: CompiledNode) -> None:
        if self._closed:
            return
        node_id = item.node_id
        run._transition(node_id, NodeStatus.READY)
        # Evicting a feedback event can run an SDK finalizer that stops the run.
        if self._closed or run._results[node_id].status != NodeStatus.READY:
            return
        self._ready_sequence += 1
        ready_node = ReadyNode(run, item)
        entry = (-item.priority, self._ready_sequence, ready_node)
        run._ready_entries[node_id] = entry
        for claim in item.claims:
            self._resource_waiters[claim.resource].push(entry)
            ready_node.resource_count += 1
        self._queue_candidate(entry)

    def _complete_node(
        self,
        run: WorkflowRun,
        node_id: str,
        status: NodeStatus,
        *,
        propagate: bool = True,
        settlements=None,
        **changes,
    ) -> None:
        run._transition(node_id, status, **changes)
        deferred = settlements is not None
        if self._journal is not None:
            if settlements is None:
                settlements = []
            settlements.append(run._results[node_id])
        # Visit affected graph edges once, rather than rescanning an entire DAG
        # after each completion. Iteration also supports very deep workflows.
        try:
            if not propagate or node_id not in run._successors:
                return
            completed = deque([node_id])
            while completed:
                predecessor = completed.popleft()
                succeeded = run._results[predecessor].status == NodeStatus.SUCCEEDED
                for successor in run._successors.get(predecessor, ()):
                    if run._results[successor].status != NodeStatus.PENDING:
                        continue
                    if succeeded:
                        run._remaining_dependencies[successor] -= 1
                        if run._remaining_dependencies[successor] == 0:
                            self._make_ready(run, run._by_id[successor])
                    else:
                        run._transition(
                            successor,
                            NodeStatus.SKIPPED,
                            error="dependency did not succeed",
                        )
                        if self._journal is not None:
                            settlements.append(run._results[successor])
                        completed.append(successor)
        finally:
            # Confirmed outcomes must reach disk even if successor admission
            # fails. Recovery must not see a finished run with running nodes.
            if not deferred and settlements:
                self._record_settlements(run, settlements)
            elif settlements is None and not run._unfinished and not run.done:
                self._finished_runs[run.run_id] = self._outcome(run)

    def _flush_results(self, *, keep_run_id: Optional[str] = None) -> None:
        """Drain a partial batch before switching runs, writes or scheduler turns."""
        if self._pending_results is None:
            return
        run_id, results = self._pending_results
        if run_id != keep_run_id:
            self._pending_results = None
            self._write_journal("_settle_many", run_id, results, None)

    def _flush_deferred_stops(self) -> None:
        while self._deferred_stops:
            run, results = self._deferred_stops.popleft()
            self._record_settlements(run, results)

    def _record_settlements(self, run: WorkflowRun, results: List[NodeResult]) -> None:
        # Successor admission can reenter cancellation while a predecessor's
        # settlement is still being assembled. Count records handed to the
        # journal, not just in-memory transitions, before finishing on disk.
        run._unrecorded -= len(results)
        outcome = self._outcome(run) if not run._unrecorded else None
        # Only adjacent successes in one run may wait for the scheduler. No
        # transaction spans a yield. A run's last result always commits now.
        limit = self._journal._result_batch_size
        if (
            limit > 1
            and len(results) == 1
            and results[0].status is NodeStatus.SUCCEEDED
            and self._driver_error is None
            and self._journal_error is None
        ):
            self._flush_results(keep_run_id=run.run_id)
            if self._pending_results is not None:
                _, pending = self._pending_results
                self._pending_results = None
                pending.extend(results)
                results = pending
            if outcome is None and len(results) < limit and self._journal_error is None:
                self._pending_results = (run.run_id, results)
                return
        if len(results) == 1:
            self._record_journal("_settle", run.run_id, results[0], outcome)
        else:
            self._record_journal("_settle_many", run.run_id, results, outcome)
        if outcome is not None:
            self._finished_runs[run.run_id] = outcome

    @staticmethod
    def _outcome(run: WorkflowRun) -> RunStatus:
        return _run_status({result.status for result in run._results.values()})

    def _finish_run(self, run: WorkflowRun) -> None:
        # A failed scheduler may retire a run without another scheduler turn.
        if self._deferred_stops:
            self._flush_deferred_stops()
        # Retiring SDK inputs can reenter admission and finish other graphs.
        outcome = self._finished_runs.pop(run.run_id, None)
        if run._deadline_timer is not None:
            run._deadline_timer.cancel()
        run._status = outcome or self._outcome(run)
        self._runs.pop(run.run_id)
        # Definitions may contain large input data. Completed handles only
        # retain results and bounded events.
        run._by_id.clear()
        run._remaining_dependencies.clear()
        run._successors.clear()
        run._ready_entries.clear()
        run._contexts.clear()
        if (
            run._confirmations is not None
            and run.idempotency_key is None
            and self._journal is not None
            and self._journal_error is None
            and not run._unrecorded
        ):
            # The journal can answer get_run() even after the caller drops
            # its handle. Keep strong references when durable writes failed.
            run._confirmations.release_results()
        run._done.set_result(None)
        if run.idempotency_key is not None and run._confirmations is None:
            self._allow_key_pruning(run)
        if not self._runs:
            self._idle.set()

    def _finish_completed_runs(self) -> None:
        """Retire terminal graphs without scanning unrelated running adapters."""
        while self._finished_runs:
            run_id = next(iter(self._finished_runs))
            self._finish_run(self._runs[run_id])

    async def _schedule(self) -> None:
        try:
            while self._runs:
                self._wake.clear()
                dispatch_pending = self._advance_scheduler()
                if self._runs:
                    if dispatch_pending:
                        # A set event does not yield. Allow callbacks and timers
                        # to run before another eager dispatch batch.
                        await asyncio.sleep(0)
                    else:
                        await self._wake.wait()
            self._clear_ready_queues()
        except (Exception, asyncio.CancelledError) as exc:
            # Contain faults before an eager factory can discard the completed
            # driver Task by raising its own instrumentation error.
            self._fail_scheduler(
                "CancelledError: workflow scheduler interrupted"
                if isinstance(exc, asyncio.CancelledError)
                else _error_text(exc)
            )

    def _clear_ready_queues(self) -> None:
        """Release ready definitions without changing active workers or leases."""
        self._ready_heap.clear()
        for waiters in self._resource_waiters.values():
            waiters.clear()

    def _advance_scheduler(self) -> bool:
        """Advance a bounded turn; report whether ready work needs another turn."""
        if self._pending_results is not None:
            self._flush_results()
        if self._deferred_stops:
            self._flush_deferred_stops()
        self._finish_completed_runs()

        if self._journal_error is not None:
            return False

        # Each resource exposes only its first eligible waiter. A single busy
        # arm with thousands of queued actions costs O(log N) per completion,
        # without repeatedly scanning the whole blocked backlog.
        attempts = 0
        while self._ready_heap and self._running_count < self._max_concurrency:
            if attempts == _DISPATCH_BATCH_SIZE:
                return True
            attempts += 1
            entry = self._ready_heap.pop()
            ready_node = entry[2]
            ready_node.dispatch_queued = False
            run, item = ready_node.run, ready_node.item
            assert run is not None and item is not None
            # Waiting graphs have their own timers. Check only this candidate
            # before reserving anything, even if the loop delayed its timer.
            self._check_run_deadline(run)
            node_id = item.node_id
            if run._ready_entries.get(node_id) is not entry or not self._can_start(entry):
                continue
            context = ActionContext(
                run.run_id,
                node_id,
                lambda data, r=run, n=node_id: r._emit(n, "feedback", data),
                max_pending_feedback=self._max_pending_feedback,
                max_feedback_bytes=self._max_feedback_bytes,
                checkpoint=lambda data, r=run, n=node_id: self._checkpoint_node(
                    r, n, data
                ),
                feedback_overflow=lambda count, r=run, n=node_id: r._emit(
                    n, "feedback_overflow", {"dropped": count}
                ),
            )
            run._contexts[node_id] = context
            context._cancel_observer = partial(self._context_cancelled, run, node_id, context)
            self._leases[context.operation_id] = item.claims
            for claim in item.claims:
                self._used[claim.resource] += claim.units
            self._running_count += 1
            del run._ready_entries[node_id]
            for claim in item.claims:
                self._resource_waiters[claim.resource].pop()
            # Publish once queue and lease accounting are coherent for callbacks.
            run._transition(node_id, NodeStatus.RUNNING, started_at=time.time())
            for claim in item.claims:
                self._wake_waiter(self._resource_waiters[claim.resource])
            try:
                worker = self._spawn(self._execute(run, item, context))
            except Exception as exc:
                if run._results[node_id].status.terminal:
                    log_error(
                        "Task factory failed after action completion: %s",
                        _error_text(exc),
                    )
                    continue
                self._settle(
                    run,
                    item,
                    context,
                    (
                        NodeStatus.UNKNOWN
                        if context._handler_started
                        else NodeStatus.FAILED
                    ),
                    error="could not start action: " + _error_text(exc),
                )
            else:
                self._workers.add(worker)
                self._workers_drained.clear()
                worker.add_done_callback(partial(self._worker_done, run, item, context))
        return False

    def _worker_done(
        self,
        run: WorkflowRun,
        item: CompiledNode,
        context: ActionContext,
        worker: asyncio.Future,
    ) -> None:
        self._workers.discard(worker)
        if not self._workers:
            self._workers_drained.set()
        if context.operation_id in self._draining:
            self._draining.remove(context.operation_id)
            context._finish()
            run._contexts.pop(item.node_id, None)
            self._running_count -= 1
            run._emit(item.node_id, "adapter_drained")
            self._wake.set()
        exception = None if worker.cancelled() else worker.exception()
        if run._results[item.node_id].status.terminal:
            if exception is not None or worker.cancelled():
                # The action outcome can be confirmed before successor admission
                # fails. Preserve that outcome and stop the remaining scheduler
                # work rather than leaving a graph waiting with no wake source.
                error = (
                    "CancelledError: action completion interrupted"
                    if worker.cancelled()
                    else "action completion failed: " + _error_text(exception)
                )
                self._fail_scheduler(error)
            return
        # A task cancelled before its coroutine starts cannot run its finally
        # block. No device was invoked in that case, so the reservation is free.
        if context._handler_started:
            context._request_cancel("adapter_interrupted")
            status = NodeStatus.UNKNOWN
        else:
            status = NodeStatus.CANCELLED if worker.cancelled() else NodeStatus.FAILED
        error = (
            _error_text(exception)
            if exception is not None
            else "action worker interrupted"
        )
        self._settle(run, item, context, status, error=error)

    async def _execute(
        self,
        run: WorkflowRun,
        node: CompiledNode,
        context: ActionContext,
    ) -> None:
        timer = None
        node_deadline = None
        output = None
        error = None
        status = NodeStatus.SUCCEEDED
        # Keep every enclosing scope visible to wait-cycle checks. Weak entries
        # do not retain finished engines through long-lived child task contexts.
        execution_token = _current_execution.set(
            (
                *_current_execution.get(),
                (weakref.ref(self), weakref.ref(context)),
            )
        )
        try:
            self._check_driver()
            if node.timeout is not None:
                node_deadline = self._loop.time() + node.timeout
                timer = self._loop.call_at(
                    node_deadline, self._expire_node, run, node.node_id
                )
            self._check_run_deadline(run)
            if context.cancel_requested:
                status = NodeStatus.CANCELLED
                error = context.cancel_reason
            else:
                outcome = await self._invoke_action(run, node, context, node_deadline)
                if isinstance(outcome, ActionOutcome):
                    status, output, error = (
                        outcome.status,
                        outcome.output,
                        outcome.error,
                    )
                else:
                    output = outcome
        except ActionCancelled as exc:
            status = NodeStatus.CANCELLED
            error = _error_text(exc)
        except asyncio.CancelledError as exc:
            context._request_cancel("adapter_interrupted")
            status = (
                NodeStatus.UNKNOWN if context._handler_started else NodeStatus.CANCELLED
            )
            error = _error_text(exc)
        except ExecutionUncertain as exc:
            status = NodeStatus.UNKNOWN
            error = _error_text(exc)
        except JournalError as exc:
            status = (
                NodeStatus.UNKNOWN if context._handler_started else NodeStatus.FAILED
            )
            error = _error_text(exc)
        except Exception as exc:
            status = NodeStatus.FAILED
            error = _error_text(exc)
        finally:
            if timer is not None:
                timer.cancel()
            _current_execution.reset(execution_token)

        if status != NodeStatus.SUCCEEDED and output is not None:
            # A failing custom schema can mutate its diagnostic data.
            try:
                output = _snapshot(output, max_bytes=self._max_output_bytes)
            except (Exception, asyncio.CancelledError):
                output = None

        # An adapter that monopolizes the loop can postpone timers; completion
        # still has to respect the elapsed budget. This cannot provide hard stop.
        try:
            self._check_run_deadline(run)
            if node_deadline is not None and self._loop.time() >= node_deadline:
                self._expire_node(run, node.node_id)
            if (
                context._stop_deadline is not None
                and self._loop.time() >= context._stop_deadline
            ):
                self._stop_confirmation_expired(run, node.node_id, context)
            self._settle(run, node, context, status, output=output, error=error)
        except (Exception, asyncio.CancelledError) as exc:
            # Keep accounting faults inside the owned coroutine. In particular,
            # an eager factory can fail before returning its already-done Task.
            error = (
                "CancelledError: action completion interrupted"
                if isinstance(exc, asyncio.CancelledError)
                else "action completion failed: " + _error_text(exc)
            )
            self._fail_scheduler(error)

    async def _invoke_action(
        self,
        run: WorkflowRun,
        node: CompiledNode,
        context: ActionContext,
        node_deadline: Optional[float],
    ) -> Any:
        """Return expected validation/cancellation outcomes before final accounting."""
        if node.input_sources:
            inputs = resolve_inputs(
                node.inputs,
                {key: run._results[key].output for key in node.input_sources},
                max_bytes=self._max_input_bytes,
            )
        else:
            # Literal inputs already passed the byte limit at admission.
            # Ordering dependencies never contribute data to the payload.
            inputs = _copy_payload(node.inputs)
        action = self._actions[node.action]
        if action.input_schema is not None:
            inputs = action.input_schema.validate(inputs)
            if not isinstance(inputs, dict):
                return ActionOutcome.failed(
                    "CommandValidationError: validated action inputs must be a dictionary"
                )
            inputs = _snapshot(inputs, max_bytes=self._max_input_bytes)
        # Input preparation and durable fsync can delay the loop's timers.
        self._check_run_deadline(run)
        if node_deadline is not None and self._loop.time() >= node_deadline:
            self._expire_node(run, node.node_id)
        if context.cancel_requested:
            return ActionOutcome.cancelled(context.cancel_reason)
        if self._journal is not None:
            commit_error = await self._dispatch_barrier.commit(
                run, run._results[node.node_id]
            )
            if commit_error is not None:
                return ActionOutcome.failed("JournalError: " + commit_error)
            # The dispatch commit may have released several different runs.
            # Check budgets after any synchronous write for the preceding run.
            if self._pending_results is not None:
                self._flush_results(keep_run_id=run.run_id)
            self._check_run_deadline(run)
            if node_deadline is not None and self._loop.time() >= node_deadline:
                self._expire_node(run, node.node_id)
            if context.cancel_requested:
                return ActionOutcome.cancelled(context.cancel_reason)
            # A peer released by the same commit may already have failed a
            # journal write. The cooperative stop callback runs next turn.
            if self._journal_error is not None:
                return ActionOutcome.failed(self._journal_error)
        context._handler_started = True
        result = await action.handler(context, inputs)
        if isinstance(result, ActionOutcome):
            if result.status != NodeStatus.SUCCEEDED:
                return result
            result = result.output
        output = _snapshot(result, max_bytes=self._max_output_bytes)
        if action.output_schema is not None:
            if not isinstance(output, dict):
                return ActionOutcome(
                    NodeStatus.FAILED,
                    output,
                    "ActionOutputError: action output must be a dictionary",
                )
            try:
                validated_output = action.output_schema.validate(output)
            except Exception as exc:
                error = (
                    "ActionOutputError: " + exception_message(exc)
                    if isinstance(exc, CommandValidationError)
                    else _error_text(exc)
                )
                return ActionOutcome(NodeStatus.FAILED, output, error)
            if not isinstance(validated_output, dict):
                return ActionOutcome.failed(
                    "ActionOutputError: action output must be a dictionary"
                )
            output = _snapshot(validated_output, max_bytes=self._max_output_bytes)
        # Keep the ordinary success path allocation-free; explicit outcomes are
        # needed only for failure, cancellation or uncertain device ownership.
        return output

    def _settle(
        self,
        run: WorkflowRun,
        node: CompiledNode,
        context: ActionContext,
        status: NodeStatus,
        *,
        output: Any = None,
        error: Optional[str] = None,
        draining: bool = False,
    ) -> None:
        if run._results[node.node_id].status.terminal:
            return
        stop_timer = self._stop_timers.pop(context.operation_id, None)
        if stop_timer is not None:
            stop_timer.cancel()
        feedback_dropped = context._finish(draining=draining)
        if status != NodeStatus.UNKNOWN and context.cancel_requested:
            if context.cancel_reason in {"timeout", "workflow_timeout"}:
                status = NodeStatus.TIMED_OUT
            elif context.cancel_reason in {"scheduler_failed", "journal_failed"}:
                status = NodeStatus.FAILED
            else:
                status = NodeStatus.CANCELLED
            error = error or context.cancel_reason
        if self._journal is not None and error is not None:
            error = _journal_diagnostic(error)
        if status == NodeStatus.UNKNOWN:
            owner = run._hold_operations()
            self._quarantined[context.operation_id] = (owner, node.node_id)
        else:
            self._release(context.operation_id)
        if not draining:
            self._running_count -= 1
        self._complete_node(
            run,
            node.node_id,
            status,
            output=output,
            error=error,
            feedback_dropped=feedback_dropped,
        )
        if not draining:
            run._contexts.pop(node.node_id, None)
        if (
            status
            in {
                NodeStatus.FAILED,
                NodeStatus.TIMED_OUT,
                NodeStatus.UNKNOWN,
                NodeStatus.CANCELLED,
            }
            and run._policy == FailurePolicy.FAIL_FAST
            and not run._failed_fast
            and not run._cancelled
        ):
            run._failed_fast = True
            self._stop_run(run, "upstream_failure")
        if self._driver_error is not None and run._unfinished == 0:
            self._finish_run(run)
        self._wake.set()
        if status in (NodeStatus.FAILED, NodeStatus.UNKNOWN, NodeStatus.TIMED_OUT):
            log_error("Operation %s %s: %s", context.operation_id, status.value, error)
