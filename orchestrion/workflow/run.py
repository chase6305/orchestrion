"""Workflow run handles, defensive snapshots and bounded in-memory events."""

import asyncio
import time
import uuid
import weakref
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple, Union

from .actions import ActionContext
from .compiler import CompiledNode, WorkflowSettings
from .diagnostics import explain_node
from .model import (
    FailurePolicy,
    NodeResult,
    NodeStatus,
    RunResult,
    RunStatus,
    Workflow,
    WorkflowEvent,
    _name,
    _nonnegative_int,
    _operation_id,
    _timeout,
)
from .ready_queue import ReadyEntry

if TYPE_CHECKING:
    from .engine import WorkflowEngine

# Restored runs have no executable graph. All scheduling maps stay read-only.
_EMPTY_MAP = MappingProxyType({})


@dataclass
class _PendingConfirmations:
    """Keep lease accounting independent of a completed run's payloads."""

    run_id: str
    remaining: int
    _handle: Optional[Union["WorkflowRun", weakref.ReferenceType]] = None

    def handle(self) -> Optional["WorkflowRun"]:
        if isinstance(self._handle, weakref.ReferenceType):
            return self._handle()
        return self._handle

    def release_results(self) -> None:
        """Continue notifying a caller that still holds the durable run."""
        if isinstance(self._handle, WorkflowRun):
            self._handle = weakref.ref(self._handle)


class WorkflowRun:
    """A retained run handle; waiting never cancels the underlying operations."""

    def __init__(
        self,
        engine: "WorkflowEngine",
        workflow: Union[Workflow, WorkflowSettings],
        compiled: Tuple[CompiledNode, ...],
        idempotency_key: Optional[str] = None,
    ) -> None:
        self._engine = engine
        self._run_id = uuid.uuid4().hex
        self._idempotency_key = idempotency_key
        self._key_released = False
        self._deadline = (
            None if workflow.timeout is None else engine._loop.time() + workflow.timeout
        )
        self._deadline_timer = None
        self._deadline_expired = False
        self._by_id = {item.node_id: item for item in compiled}
        self._remaining_dependencies: Dict[str, int] = {}
        self._successors: Dict[str, List[str]] = defaultdict(list)
        self._ready_entries: Dict[str, ReadyEntry] = {}
        for item in compiled:
            if item.dependencies:
                node_id = item.node_id
                self._remaining_dependencies[node_id] = len(item.dependencies)
                for dependency in item.dependencies:
                    self._successors[dependency].append(node_id)
        self._unfinished = len(compiled)
        self._unrecorded = len(compiled) if engine._journal is not None else 0
        self._confirmations: Optional[_PendingConfirmations] = None
        self._policy = workflow.failure_policy
        self._results = {
            item.node_id: NodeResult(
                item.node_id, item.action, action_version=item.action_version
            )
            for item in compiled
        }
        self._contexts: Dict[str, ActionContext] = {}
        self._events = deque(maxlen=engine._max_events)
        self._recovered_at: Optional[float] = None
        self._sequence = 0
        self._cancelled = False
        self._failed_fast = False
        self._status = RunStatus.RUNNING
        self._done = engine._loop.create_future()
        for node_id in self._results:
            self._emit(node_id, "state")

    @classmethod
    def _restore(
        cls, engine: "WorkflowEngine", record: Dict[str, Any]
    ) -> "WorkflowRun":
        """Consume a validated record to build a final, non-dispatchable handle."""
        run = cls.__new__(cls)
        run._engine = engine
        run._run_id = record["run_id"]
        run._idempotency_key = record["idempotency_key"]
        run._key_released = not record.get("leases")
        run._deadline = run._deadline_timer = None
        run._deadline_expired = False
        run._by_id = run._remaining_dependencies = _EMPTY_MAP
        run._successors = run._ready_entries = _EMPTY_MAP
        run._unfinished = 0
        run._unrecorded = 0
        run._confirmations = None
        run._policy = FailurePolicy.FAIL_FAST
        run._results = {node.node_id: node for node in record.pop("nodes")}
        run._contexts = _EMPTY_MAP
        # All recovered events describe the same snapshot. Keep its timestamp
        # and sequence range until a reader asks for the retained tail.
        run._events = None
        run._recovered_at = time.time()
        run._sequence = len(run._results)
        run._cancelled = run._failed_fast = False
        run._status = RunStatus(record["status"])
        # A terminal snapshot never needs a waiter or an event-loop callback.
        run._done = None
        return run

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def idempotency_key(self) -> Optional[str]:
        return self._idempotency_key

    def operation_id(self, node_id: str) -> str:
        """Return the stable encoded ID used by adapters and reconciliation."""
        node_id = _name(node_id, "node ID")
        if node_id not in self._results:
            raise KeyError(node_id)
        return _operation_id(self.run_id, node_id)

    @property
    def done(self) -> bool:
        return self._done is None or self._done.done()

    @property
    def _key_prunable(self) -> bool:
        return self._key_released

    def _hold_operations(self, count: int = 1) -> _PendingConfirmations:
        if self._confirmations is None:
            self._confirmations = _PendingConfirmations(self.run_id, 0, self)
        self._confirmations.remaining += count
        return self._confirmations

    def snapshot(self) -> RunResult:
        """Return a defensive snapshot; terminal UNKNOWN is not a stop confirmation."""
        results = {key: node._copy() for key, node in self._results.items()}
        return RunResult(self.run_id, self._status, results)

    def explain(self, node_id: str) -> Dict[str, Any]:
        """Describe a node's current wait or unresolved stop without device I/O."""
        self._engine._check_loop()
        node_id = _name(node_id, "node ID")
        return explain_node(self, node_id)

    def events(self, after: int = 0) -> Tuple[WorkflowEvent, ...]:
        """Read bounded history; a sequence gap indicates evicted events."""
        after = _nonnegative_int(after, "after")
        if after >= self._sequence:
            return ()
        recovered = ()
        if self._recovered_at is not None:
            recovered = self._recovered_events(after)
        if self._events is None:
            return recovered
        selected_events: Iterable[WorkflowEvent] = self._events
        if after >= self._events[0].sequence:
            # Sequences increase; stop the backward scan once the cursor is reached.
            recent_events = []
            for event in reversed(self._events):
                if event.sequence <= after:
                    break
                recent_events.append(event)
            selected_events = reversed(recent_events)
        return recovered + tuple(event._copy() for event in selected_events)

    def _recovered_events(self, after: int) -> Tuple[WorkflowEvent, ...]:
        """Later reconciliations evict recovered events from the same window."""
        total = len(self._results)
        count = total - max(after, self._sequence - self._engine._max_events)
        if count <= 0:
            return ()
        # A recent cursor in a wide run only needs the last few node IDs.
        tail = list(islice(reversed(self._results.values()), count))
        return tuple(
            WorkflowEvent(
                sequence,
                self.run_id,
                node.node_id,
                "recovered",
                node.status,
                self._recovered_at,
            )
            for sequence, node in enumerate(reversed(tail), total - count + 1)
        )

    def cancel(self) -> bool:
        """Request cooperative stop. Running nodes keep their claims until quiescent."""
        self._engine._check_loop()
        if self.done or not self._unfinished or self._cancelled:
            return False
        self._cancelled = True
        self._status = RunStatus.CANCELLING
        self._engine._stop_run(self, "cancelled")
        return True

    async def wait(self, timeout: Optional[float] = None) -> RunResult:
        """Return an isolated result; caller timeouts never cancel device work."""
        self._engine._check_loop()
        timeout = _timeout(timeout)
        if self.done:
            return self.snapshot()
        self._engine._check_external_wait()
        waiter = asyncio.shield(self._done)
        if timeout is None:
            await waiter
        else:
            await asyncio.wait_for(waiter, timeout)
        return self.snapshot()

    def _emit(self, node_id: str, kind: str, detail: Any = None) -> None:
        """Record JSON owned by the engine; public reads return isolated copies."""
        if self._events is None:
            self._events = deque(maxlen=self._engine._max_events)
        self._sequence += 1
        self._events.append(
            WorkflowEvent(
                self._sequence,
                self.run_id,
                node_id,
                kind,
                self._results[node_id].status,
                time.time(),
                detail,
            )
        )

    def _transition(self, node_id: str, status: NodeStatus, **changes) -> None:
        terminal = status.terminal
        if terminal:
            changes["finished_at"] = time.time()
        self._results[node_id] = replace(
            self._results[node_id], status=status, **changes
        )
        # Publishing the event may evict SDK feedback whose finalizer calls
        # cancel(). Once the last result is terminal there is nothing to stop.
        if terminal:
            self._unfinished -= 1
        self._emit(node_id, "state", changes.get("error"))
