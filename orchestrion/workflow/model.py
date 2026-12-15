"""Transport-independent workflow definitions and execution snapshots."""

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from json import loads
from json.encoder import encode_basestring_ascii
from typing import Any, Callable, Collection, Dict, Mapping, Optional, Tuple, Union
from urllib.parse import quote

_SURROGATE_PAIR = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")


def _json_text(value: str) -> str:
    """Match JSON decoding of surrogate pairs while preserving lone surrogates."""
    # Surrogates are never printable. Keep ordinary Unicode off the regex path.
    if not str.isprintable(value) and _SURROGATE_PAIR.search(value):
        return loads(encode_basestring_ascii(value))
    return value


def _json_key(value: str) -> str:
    """Use the same field name for dictionary lookup and durable JSON."""
    if type(value) is not str:
        value = str.__str__(value)
    return value if value.isascii() else _json_text(value)


def _name(value: str, label: str) -> str:
    """Capture the text used for identity before SQLite can adapt a subclass."""
    if not isinstance(value, str) or not str.strip(value):
        raise ValueError("{} must be a nonempty string".format(label))
    return value if type(value) is str else str.__str__(value)


def _error_message(value: str, label: str) -> str:
    """Capture diagnostics without invoking SDK truth tests or SQLite adapters."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string or None")
    return str.__str__(value)


def _operation_id(run_id: str, node_id: str) -> str:
    """Encode one node component so nested paths cannot alias literal slashes."""
    return run_id + "/" + quote(node_id, safe="", errors="surrogatepass")


def _positive_int(value: int, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or int.__int__(value) < 1:
        raise ValueError("{} must be a positive integer".format(label))


def _nonnegative_int(value: int, label: str) -> int:
    """Capture a primitive cursor or retention count before doing arithmetic."""
    if isinstance(value, bool) or not isinstance(value, int) or int.__int__(value) < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return int.__int__(value)


def _timeout(value: Optional[float]) -> Optional[float]:
    """Capture a primitive budget before it reaches event-loop timer arithmetic."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Preserve integral JSON fingerprints used by existing durable keys.
        value = int.__int__(value) if isinstance(value, int) else float.__float__(value)
        if 0 < value <= 1e12 and math.isfinite(value):
            return value
    raise ValueError("timeout must be finite, positive, at most 1e12, or None")


@dataclass(frozen=True)
class Resource:
    """A named capacity shared by every workflow in one engine."""

    name: str
    capacity: int = 1

    def __post_init__(self) -> None:
        name = _name(self.name, "resource name")
        object.__setattr__(self, "name", _json_key(name))
        _positive_int(self.capacity, "resource capacity")
        object.__setattr__(self, "capacity", int.__int__(self.capacity))


@dataclass(frozen=True)
class ResourceClaim:
    resource: str
    units: int = 1

    def __post_init__(self) -> None:
        name = _name(self.resource, "claimed resource")
        object.__setattr__(self, "resource", _json_key(name))
        _positive_int(self.units, "claim units")
        object.__setattr__(self, "units", int.__int__(self.units))


@dataclass(frozen=True)
class OutputRef:
    """Bind an input to an upstream JSON output; also implies a dependency."""

    node_id: str
    path: Tuple[Union[str, int], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _name(self.node_id, "output node ID"))
        if isinstance(self.path, (str, bytes)):
            raise TypeError("output path must be a sequence of keys or indices")
        path = []
        for part in self.path:
            if isinstance(part, str):
                part = _json_key(part)
            elif isinstance(part, int) and not isinstance(part, bool):
                part = int.__int__(part)
                if part < 0:
                    raise ValueError("output indices must be nonnegative")
            else:
                raise TypeError(
                    "output path must contain string keys or integer indices"
                )
            path.append(part)
        object.__setattr__(self, "path", tuple(path))


# Compact JSON bytes in a reference excluding the quoted ID and path elements.
_REFERENCE_BYTES = len('{"$output":{"node_id":"","path":[]}}') - 2


def _snapshot(
    value: Any,
    *,
    references: bool = False,
    max_bytes: Optional[int] = None,
    input_sources: Optional[Dict[str, None]] = None,
    resolve_reference: Optional[Callable[[OutputRef], Any]] = None,
) -> Any:
    """Copy finite JSON, recording template sources or resolving their outputs."""
    if input_sources is not None:
        references = True
    if max_bytes is None:
        if value is None or isinstance(value, int):
            return value
        if isinstance(value, str):
            return value if str.isascii(value) else _json_text(value)
    ancestors = set()

    if max_bytes is not None:
        remaining = max_bytes

        def exceeded() -> None:
            raise PayloadLimitError("JSON payload exceeds {} bytes".format(max_bytes))

        def charge(amount: int) -> None:
            nonlocal remaining
            remaining -= amount
            if remaining < 0:
                exceeded()

        def scalar(item: Any) -> None:
            if isinstance(item, str):
                # Reject huge strings before allocating their escaped representation.
                if str.__len__(item) + 2 > remaining:
                    exceeded()
                charge(len(encode_basestring_ascii(item)))
            elif item is None or item is True:
                charge(4)  # null / true
            elif item is False:
                charge(5)
            elif isinstance(item, int):
                # For large integers, use a lower bound on log10(2) to reject
                # oversized values before attempting decimal conversion.
                bits = int.bit_length(item)
                if bits > 64:
                    minimum_size = (bits - 1) * 30102 // 100000 + 1
                    if int.__lt__(item, 0):
                        minimum_size += 1
                    if minimum_size > remaining:
                        exceeded()
                charge(len(int.__repr__(item)))
            else:
                # visit() only passes finite floats through this branch.
                charge(len(float.__repr__(item)))

    def visit(item: Any, resolve) -> Any:
        if item is None or isinstance(item, int):
            if max_bytes is not None:
                scalar(item)
            return item
        if isinstance(item, str):
            if max_bytes is not None:
                scalar(item)
            return item if str.isascii(item) else _json_text(item)
        if isinstance(item, float) and math.isfinite(item):
            if max_bytes is not None:
                scalar(item)
            return item
        if (references or resolve is not None) and isinstance(item, OutputRef):
            if type(item) is not OutputRef:
                # Subclasses may derive a field from mutable SDK state. Use
                # the same node and path for validation, hashing and dispatch.
                item = OutputRef(item.node_id, item.path)
            if resolve is not None:
                # Only the template may contain bindings. Visit the selected
                # output as ordinary data, charging the same running budget.
                return visit(resolve(item), None)
            if input_sources is not None:
                input_sources[item.node_id] = None
            if max_bytes is not None:
                # The constructor already normalizes the path to a tuple of scalars.
                charge(_REFERENCE_BYTES + max(0, len(item.path) - 1))
                scalar(item.node_id)
                for part in item.path:
                    scalar(part)
            return item
        if isinstance(item, (dict, list, tuple)):
            identity = id(item)
            if identity in ancestors:
                raise ValueError("workflow data must not contain cycles")
            ancestors.add(identity)
            try:
                if max_bytes is not None:
                    charge(2)
                if isinstance(item, dict):
                    result = {}
                    for key, child in item.items():
                        if not isinstance(key, str):
                            raise TypeError(
                                "workflow data requires string dictionary keys"
                            )
                        if max_bytes is not None:
                            scalar(key)
                            charge(1)
                        key = _json_key(key)
                        if key in result:
                            raise ValueError("duplicate JSON object key")
                        result[key] = visit(child, resolve)
                else:
                    result = [visit(child, resolve) for child in item]
                # Count separators from copied entries, not subclass lengths.
                if max_bytes is not None and len(result) > 1:
                    charge(len(result) - 1)
                return result
            finally:
                ancestors.remove(identity)
        raise TypeError("workflow data must be finite JSON values or input OutputRefs")

    try:
        return visit(value, resolve_reference)
    finally:
        # Break the recursive closure's cycle between node snapshots.
        visit = None


def _copy_payload(value: Any) -> Any:
    """Copy engine-owned JSON without invoking user-defined deepcopy hooks."""
    if value is None:
        return None
    kind = type(value)
    if kind is dict or kind is list:
        if not value:
            return value.copy()
        try:
            return _copy_tree(value)
        except RecursionError:
            # Release the recursive frames before trying a deeper journal tree.
            pass
        return _copy_deep_payload(value)
    if kind is int or kind is str or kind is bool:
        return value
    if kind is float and math.isfinite(value):
        return value
    return _snapshot(value)


def _copy_tree(value: Any) -> Any:
    # Copy common leaves inline. An explicit loop uses one stack frame per
    # list even on Python versions where comprehensions use another frame.
    if type(value) is dict:
        result = {}
        for key, child in value.items():
            if type(child) is int or type(child) is str:
                result[key] = child
            else:
                result[key] = _copy_tree(child)
        return result
    if type(value) is list:
        items = []
        for child in value:
            kind = type(child)
            if kind is int or kind is str or (kind is float and math.isfinite(child)):
                items.append(child)
            else:
                items.append(_copy_tree(child))
        return items
    if value is None or type(value) is bool:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return _snapshot(value)


def _copy_deep_payload(value: Any) -> Any:
    """Copy a JSON tree iteratively if its decoder allowed deeper nesting."""
    result = value.copy()
    stack = [(value, result)]
    seen = {id(value)}
    while stack:
        source, target = stack.pop()
        children = source.items() if type(source) is dict else enumerate(source)
        for key, child in children:
            if type(child) is dict or type(child) is list:
                if id(child) in seen:
                    # Journal trees never alias. Recheck bindings for cycles.
                    return _snapshot(value)
                seen.add(id(child))
                target[key] = child.copy()
                stack.append((child, target[key]))
            else:
                target[key] = _copy_payload(child)
    return result


class FailurePolicy(str, Enum):
    FAIL_FAST = "fail_fast"
    CONTINUE_INDEPENDENT = "continue_independent"


@dataclass(frozen=True)
class Node:
    node_id: str
    action: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    after: Tuple[str, ...] = ()
    claims: Tuple[ResourceClaim, ...] = ()
    priority: int = 0
    timeout: Optional[float] = None
    stop_timeout: Optional[float] = None

    def __post_init__(self) -> None:
        node_id = _name(self.node_id, "node ID")
        action = _name(self.action, "action name")
        if node_id is not self.node_id:
            object.__setattr__(self, "node_id", node_id)
        if action is not self.action:
            object.__setattr__(self, "action", action)
        if not isinstance(self.inputs, Mapping):
            raise TypeError("node inputs must be a mapping")
        # Even an empty mapping needs its own copy. Only populated mappings
        # need the recursive JSON and output-reference validation pass.
        inputs = dict(self.inputs)
        if inputs:
            inputs = _snapshot(inputs, references=True)
        object.__setattr__(self, "inputs", inputs)
        if type(self.after) is not tuple:
            if isinstance(self.after, (str, bytes)):
                raise TypeError("after must be a sequence of node IDs")
            object.__setattr__(self, "after", tuple(self.after))
        for dependency in self.after:
            if _name(dependency, "dependency") is not dependency:
                # Only SDK string subclasses need a new dependency tuple.
                after = tuple(_name(dep, "dependency") for dep in self.after)
                object.__setattr__(self, "after", after)
                break
        if type(self.claims) is not tuple:
            object.__setattr__(self, "claims", tuple(self.claims))
        for claim in self.claims:
            if not isinstance(claim, ResourceClaim):
                raise TypeError("claims must contain ResourceClaim objects")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise TypeError("priority must be an integer")
        object.__setattr__(self, "priority", int.__int__(self.priority))
        if self.timeout is not None:
            object.__setattr__(self, "timeout", _timeout(self.timeout))
        if self.stop_timeout is not None:
            object.__setattr__(self, "stop_timeout", _timeout(self.stop_timeout))


@dataclass(frozen=True)
class Workflow:
    nodes: Tuple[Node, ...]
    failure_policy: FailurePolicy = FailurePolicy.FAIL_FAST
    timeout: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        if not self.nodes or any(not isinstance(node, Node) for node in self.nodes):
            raise ValueError("workflow requires at least one Node")
        if type(self.failure_policy) is not FailurePolicy:
            policy = FailurePolicy(_name(self.failure_policy, "failure policy"))
            object.__setattr__(self, "failure_policy", policy)
        if self.timeout is not None:
            object.__setattr__(self, "timeout", _timeout(self.timeout))


class NodeStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    CANCELLING = "cancelling"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    SKIPPED = "skipped"
    UNKNOWN = "unknown"

    @property
    def terminal(self) -> bool:
        return self in _TERMINAL


_TERMINAL = frozenset(
    {
        NodeStatus.SUCCEEDED,
        NodeStatus.FAILED,
        NodeStatus.CANCELLED,
        NodeStatus.TIMED_OUT,
        NodeStatus.SKIPPED,
        NodeStatus.UNKNOWN,
    }
)


class RunStatus(str, Enum):
    RUNNING = "running"
    CANCELLING = "cancelling"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NEEDS_ATTENTION = "needs_attention"


def _run_status(statuses: Collection[NodeStatus]) -> RunStatus:
    """Use the same terminal outcome for live completion and journal recovery."""
    if NodeStatus.UNKNOWN in statuses:
        return RunStatus.NEEDS_ATTENTION
    if NodeStatus.FAILED in statuses or NodeStatus.TIMED_OUT in statuses:
        return RunStatus.FAILED
    if NodeStatus.CANCELLED in statuses:
        return RunStatus.CANCELLED
    return RunStatus.SUCCEEDED


@dataclass(frozen=True)
class ActionOutcome:
    """An adapter's explicit result, including failures returned without raising.

    FAILED and CANCELLED confirm device quiescence. UNKNOWN keeps resource leases
    quarantined. Deadline outcomes belong to the engine, not the adapter.
    """

    status: NodeStatus
    output: Any = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        # Enum lookup uses the input's hash and equality. An SDK must not be
        # able to reinterpret the text "unknown" as a confirmed outcome.
        status = self.status
        if type(status) is not NodeStatus:
            status = NodeStatus(_name(status, "action status"))
        if status not in (
            NodeStatus.SUCCEEDED,
            NodeStatus.FAILED,
            NodeStatus.CANCELLED,
            NodeStatus.UNKNOWN,
        ):
            raise ValueError(
                "action outcome must be succeeded, failed, cancelled or unknown"
            )
        if self.error is not None:
            object.__setattr__(self, "error", _error_message(self.error, "action error"))
        object.__setattr__(self, "status", status)

    @classmethod
    def failed(cls, error: str) -> "ActionOutcome":
        return cls(NodeStatus.FAILED, error=error)

    @classmethod
    def cancelled(cls, error: Optional[str] = None) -> "ActionOutcome":
        return cls(NodeStatus.CANCELLED, error=error)

    @classmethod
    def unknown(cls, error: str) -> "ActionOutcome":
        return cls(NodeStatus.UNKNOWN, error=error)


@dataclass(frozen=True)
class NodeResult:
    node_id: str
    action: str
    status: NodeStatus = NodeStatus.PENDING
    output: Any = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    feedback_dropped: int = 0
    checkpoint: Any = None
    action_version: Optional[str] = None

    def _copy(self) -> "NodeResult":
        return NodeResult(
            node_id=self.node_id,
            action=self.action,
            status=self.status,
            output=_copy_payload(self.output),
            error=self.error,
            started_at=self.started_at,
            finished_at=self.finished_at,
            feedback_dropped=self.feedback_dropped,
            checkpoint=_copy_payload(self.checkpoint),
            action_version=self.action_version,
        )


@dataclass(frozen=True)
class RunResult:
    run_id: str
    status: RunStatus
    nodes: Dict[str, NodeResult]


@dataclass(frozen=True)
class WorkflowEvent:
    sequence: int
    run_id: str
    node_id: str
    kind: str
    status: NodeStatus
    timestamp: float
    detail: Any = None

    def _copy(self) -> "WorkflowEvent":
        return WorkflowEvent(
            self.sequence,
            self.run_id,
            self.node_id,
            self.kind,
            self.status,
            self.timestamp,
            _copy_payload(self.detail),
        )


class ActionCancelled(Exception):
    """Adapter confirms the operation is quiescent after cooperative cancellation."""


class ExecutionUncertain(Exception):
    """An operation may still be active: keep its resources quarantined."""


class ActionOutputError(ValueError):
    """A completed action returned data that violates its declared output schema."""


class PayloadLimitError(ValueError):
    """A JSON input, output or feedback report exceeds its configured byte budget."""
