"""Validate the whole graph before any adapter can perform device I/O."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from hashlib import sha256
from json import JSONEncoder
from typing import Any, Dict, Mapping, Optional, Tuple

from orchestrion.schema import CommandValidationError

from .actions import Action
from .model import (
    Node,
    OutputRef,
    Resource,
    ResourceClaim,
    Workflow,
    _copy_payload,
    _snapshot,
)


@dataclass(frozen=True)
class CompiledNode:
    node: Node
    dependencies: Tuple[str, ...]
    claims: Tuple[ResourceClaim, ...]
    action_version: Optional[str] = None


def _is_output_reference(value: Any) -> bool:
    return isinstance(value, OutputRef)


def _output_references(value: Any):
    if isinstance(value, OutputRef):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _output_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _output_references(child)


def merge_claims(*groups: Tuple[ResourceClaim, ...]) -> Tuple[ResourceClaim, ...]:
    """An action's mandatory claim is a floor; node claims can only increase it."""
    claims: Dict[str, int] = {}
    for group in groups:
        seen = set()
        for claim in group:
            if claim.resource in seen:
                raise ValueError("duplicate resource claim: " + claim.resource)
            seen.add(claim.resource)
            claims[claim.resource] = max(claim.units, claims.get(claim.resource, 0))
    return tuple(ResourceClaim(name, units) for name, units in sorted(claims.items()))


def check_claims(
    claims: Tuple[ResourceClaim, ...], resources: Mapping[str, Resource]
) -> None:
    for claim in claims:
        if claim.resource not in resources:
            raise ValueError("unknown resource: " + claim.resource)
        if claim.units > resources[claim.resource].capacity:
            raise ValueError("claim exceeds capacity: " + claim.resource)


def _capture_node(node: Node, limit: Optional[int]) -> Node:
    """Resolve input-derived metadata before looking up an action or its claims."""
    if type(node) is not Node:
        # A subclass can derive its action or dependencies in __post_init__.
        # Run it once on the latest inputs, then own a plain execution definition.
        inputs = _snapshot(node.inputs, references=True, max_bytes=limit)
        node = replace(node, inputs=inputs)
    owned = Node(
        node.node_id,
        node.action,
        inputs=node.inputs if limit is None else {},
        after=node.after,
        claims=node.claims,
        priority=node.priority,
        timeout=node.timeout,
        stop_timeout=node.stop_timeout,
    )
    if limit is not None:
        # A bounded snapshot already isolates the tree. Passing it through
        # Node.__post_init__ a second time would copy every container twice.
        inputs = _snapshot(node.inputs, references=True, max_bytes=limit)
        if not isinstance(inputs, dict):
            raise TypeError("node inputs must be a mapping")
        object.__setattr__(owned, "inputs", inputs)
    return owned


def compile_workflow(
    workflow: Workflow,
    actions: Mapping[str, Action],
    resources: Mapping[str, Resource],
    max_nodes: int,
    max_input_bytes: Optional[int] = None,
) -> Tuple[CompiledNode, ...]:
    """Compile against the validated action registry owned by a WorkflowEngine."""
    if not isinstance(workflow, Workflow):
        raise TypeError("expected a Workflow")
    if len(workflow.nodes) > max_nodes:
        raise ValueError("workflow exceeds max_nodes_per_run")
    # Drain templates in order so large graphs never need two full sets of
    # schema inputs. The output schemas also index forward dependencies.
    definitions = deque()
    output_schemas = {}
    for original in workflow.nodes:
        node = _capture_node(original, max_input_bytes)
        if node.node_id in output_schemas:
            raise ValueError("duplicate node ID: " + node.node_id)
        if node.action not in actions:
            raise ValueError("unknown action: " + node.action)
        action = actions[node.action]
        # Registered action claims are immutable and already normalized. Only
        # node-level overrides require merging and allocating new claim objects.
        claims = (
            merge_claims(action.claims, node.claims) if node.claims else action.claims
        )
        check_claims(claims, resources)
        schema = action.input_schema
        if schema is not None:
            if next(_output_references(node.inputs), None) is not None:
                schema.validate_template(node.inputs, is_deferred=_is_output_reference)
            else:
                schema.validate(dict(node.inputs))
        definitions.append((node, claims, action))
        output_schemas[node.node_id] = action.output_schema

    nodes: Dict[str, CompiledNode] = {}
    successors = defaultdict(list)
    indegree = {}
    ready = deque()
    while definitions:
        node, claims, action = definitions.popleft()
        node_id = node.node_id
        # A schema can rewrite earlier bindings or retain the dictionary.
        # Capture the final template before deriving paths and dependencies.
        if action.input_schema is not None:
            node = _capture_node(node, max_input_bytes)
        references = tuple(_output_references(node.inputs)) if node.inputs else ()
        dependencies = node.after
        if references or len(dependencies) > 1:
            dependencies = tuple(
                dict.fromkeys((*dependencies, *(ref.node_id for ref in references)))
            )
        nodes[node_id] = CompiledNode(node, dependencies, claims, action.version)
        if dependencies:
            indegree[node_id] = len(dependencies)
        else:
            ready.append(node_id)
        for dependency in dependencies:
            if dependency not in output_schemas:
                raise ValueError("unknown dependency: " + dependency)
            successors[dependency].append(node_id)
        for reference in references:
            schema = output_schemas[reference.node_id]
            if schema is not None:
                try:
                    schema.validate_path(reference.path)
                except CommandValidationError as exc:
                    raise ValueError(
                        "invalid output reference from {!r} to {!r}: {}".format(
                            reference.node_id, node_id, exc
                        )
                    ) from exc

    ordered = []
    while ready:
        node_id = ready.popleft()
        ordered.append(nodes[node_id])
        for successor in successors.get(node_id, ()):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if len(ordered) != len(nodes):
        raise ValueError("workflow dependencies contain a cycle")
    return tuple(ordered)


def resolve_inputs(
    value: Any, outputs: Mapping[str, Any], *, max_bytes: Optional[int] = None
) -> Any:
    """Isolate every binding before a schema or handler can mutate it."""
    # With a budget, borrow the engine's outputs until the bounded snapshot.
    # Copying each reference first could expand a small template many times
    # over its limit before we had a chance to reject it.
    inputs = _bind_inputs(value, outputs, copy_outputs=max_bytes is None)
    return inputs if max_bytes is None else _snapshot(inputs, max_bytes=max_bytes)


def _bind_inputs(value: Any, outputs: Mapping[str, Any], copy_outputs: bool) -> Any:
    if isinstance(value, OutputRef):
        result = outputs[value.node_id]
        for index, part in enumerate(value.path):
            try:
                if isinstance(part, str) and isinstance(result, dict):
                    result = result[part]
                elif isinstance(part, int) and isinstance(result, list):
                    result = result[part]
                else:
                    raise ValueError("output path type mismatch")
            except (KeyError, IndexError, ValueError) as exc:
                # Keep exception categories compatible while identifying the
                # upstream node and the first path component that failed.
                raise type(exc)(
                    "cannot resolve output from node {!r} at path {!r}: {}".format(
                        value.node_id, value.path[: index + 1], exc
                    )
                ) from exc
        return _copy_payload(result) if copy_outputs else result
    if isinstance(value, dict):
        return {
            key: _bind_inputs(child, outputs, copy_outputs)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_bind_inputs(child, outputs, copy_outputs) for child in value]
    return value


def describe_inputs(value: Any) -> Any:
    """Render input bindings in a JSON preview; this is not an executable codec."""
    if isinstance(value, OutputRef):
        return {"$output": {"node_id": value.node_id, "path": list(value.path)}}
    if isinstance(value, dict):
        return {key: describe_inputs(child) for key, child in value.items()}
    if isinstance(value, list):
        return [describe_inputs(child) for child in value]
    return value


_FINGERPRINT_ENCODER = JSONEncoder(allow_nan=False, separators=(",", ":"))
_FINGERPRINT_BATCH_SIZE = 16


def _tag_input(value: Any) -> tuple:
    """Distinguish references from literal preview-shaped JSON in the digest."""
    if type(value) is dict:
        return ("object", [(key, _tag_input(value[key])) for key in sorted(value)])
    if type(value) is list:
        return ("array", [_tag_input(child) for child in value])
    if isinstance(value, OutputRef):
        return ("reference", value.node_id, value.path)
    return ("value", value)


def _fingerprint_node(item: CompiledNode) -> tuple:
    node = item.node
    return (
        node.node_id,
        node.action,
        item.action_version,
        _tag_input(node.inputs) if node.inputs else ("object", ()),
        sorted(item.dependencies) if len(item.dependencies) > 1 else item.dependencies,
        [(claim.resource, claim.units) for claim in item.claims] if item.claims else (),
        node.priority,
        node.timeout,
        node.stop_timeout,
    )


def _fingerprint_bytes(value: Any) -> bytes:
    return _FINGERPRINT_ENCODER.encode(value).encode("ascii")


def submission_fingerprint(
    workflow: Workflow, compiled: Tuple[CompiledNode, ...]
) -> str:
    """Hash the v1 JSON definition in FIFO order, tagging one batch at a time."""
    header = (workflow.failure_policy.value, workflow.timeout)
    size = _FINGERPRINT_BATCH_SIZE
    if len(compiled) <= size:
        definition = (*header, [_fingerprint_node(item) for item in compiled])
        return sha256(_fingerprint_bytes(definition)).hexdigest()

    # Preserve the exact [policy,timeout,[node,...]] bytes of existing keys.
    # Omit the header's closing bracket and each batch's outer brackets.
    digest = sha256(_fingerprint_bytes(header)[:-1])
    digest.update(b",[")
    for start in range(0, len(compiled), size):
        if start:
            digest.update(b",")
        batch = compiled[start : start + size]
        encoded = _fingerprint_bytes([_fingerprint_node(item) for item in batch])
        digest.update(memoryview(encoded)[1:-1])
    digest.update(b"]]")
    return digest.hexdigest()
