# Experimental workflows

`orchestrion.workflow` coordinates device-independent DAGs in one event loop.
Use it for dependencies and shared resources across arms, fixtures, vision,
speech or mobile bases. See the [architecture and migration design
(中文)](architecture-v3.md) for scope and roadmap. Each physical device needs one
command owner when migrating from TaskPilot.

## Start with a simulated cell

```bash
python -m examples.heterogeneous_workflow --preview
python -m examples.heterogeneous_workflow
```

The planner builds a graph from a capability catalog; the engine validates it
before dispatch. `Action` registers a handler and its minimum resource claims,
`Resource` defines capacity, and `Node` calls an action. `after` adds ordering;
`OutputRef` adds a dependency and binds a producer's result into an input.

```python
import asyncio

from orchestrion.workflow import Action, Node, OutputRef, Workflow, WorkflowEngine


async def detect(context, inputs):
    return {"pose": [0.4, 0.1, 0.2]}


async def inspect(context, inputs):
    return {"inspected": inputs["pose"]}


async def main():
    async with WorkflowEngine([
        Action("detect", detect), Action("inspect", inspect),
    ]) as engine:
        run = engine.submit(Workflow((
            Node("detect", "detect"),
            Node("inspect", "inspect", {"pose": OutputRef("detect", ("pose",))}),
        )))
        print((await run.wait(timeout=2)).status.value)


asyncio.run(main())
```

Real devices declare resource claims; capacities apply across every run in an
engine. `BlockingAction` wraps blocking SDK calls in a supplied or default
`ThreadPoolExecutor`. Queued wrappers check cancellation before device I/O;
already-started calls drain while retaining claims. Async handlers must keep the
event loop free. Express ordering through graph dependencies: an action cannot
wait on a run or close its own engine.

Dispatch runs in bounded turns so large ready batches, including eager tasks,
yield to cancellation callbacks and timers. Follow-up submissions from an action
reuse the scheduler being started rather than recursively starting another one.
Completed graphs retire through a FIFO queue, so unrelated waiting adapters do
not add a full active-run scan to every completion. Their live workers still
consume concurrency until cleanup exits. Workflow deadline timers expire waiting
graphs; candidate deadlines are checked before new resource reservations, including
when a blocked event loop delayed timer delivery.
The engine retires its references to quiescent contexts during long graphs;
draining contexts stay available for late recovery tickets until SDK cleanup exits.

Unexpected coroutine cancellation also keeps a running `BlockingAction` in
engine accounting until its SDK call exits. Its cancellation token prevents queued
wrappers from entering device I/O. Configure `stop_timeout` to report `UNKNOWN`
after a bounded stop wait; the still-draining SDK call keeps its concurrency slot
and resource claims, and `confirm_quiescent()` remains blocked until it exits.

## Contracts and bounds

Actions accept `input_schema` and `output_schema` using `RequestSchema` and
`FieldSpec`. Compilation checks known inputs even when other fields contain
references, and rejects structurally impossible output paths. Bound inputs get
full validation immediately before dispatch. Output violations fail the producer
with `ActionOutputError` and skip its dependants; retained JSON remains available
for diagnosis. Optional or dynamic data still requires runtime validation.

Registration captures the current resource capacities, action handlers,
versions and mandatory claims, including fields supplied by subclasses.
The handler itself can still use a live SDK connection. Update the action
version when a binding change affects what the device will do.

`validate()` and `submit()` each read a workflow's nodes, failure policy
and timeout once. For a `Workflow` subclass, the captured values govern
the node limit, replay key, deadline and failure handling for that call.

If a `Node` subclass derives its action or dependencies from mutable inputs in
`__post_init__`, compilation refreshes those fields before selecting the action's
schema, version and resource claims. The compiled plan keeps the checked
fields, merged claims and dependencies in one record per step. It releases
the source definitions. The input limit also applies to defaults added by
the subclass.

If a custom schema rewrites an input binding, compilation captures the final
template and rechecks the input limit, source nodes, paths and cycles before
admission. The submission fingerprint and dispatch use the same captured
bindings. Editing a dictionary retained by the schema after submission cannot
change the admitted command.

JSON field names and `OutputRef` paths use plain strings and nonnegative integer
indices. A template snapshot converts an `OutputRef` subclass to a plain
reference. Later changes to a dynamic path cannot redirect a submitted command.
The engine treats a UTF-16 surrogate pair in JSON text or a resource
name as the corresponding Unicode character, matching the JSON decoder. This
keeps inputs, results and checkpoints consistent across replay. Two keys that
encode to the same field name are rejected. Reading an older record with
duplicate fields or nonfinite JSON numbers raises `JournalError`. This
includes exponents that overflow a Python float.

Optional engine limits `max_input_bytes_per_node`, `max_output_bytes_per_node`
and `max_feedback_bytes_per_report` measure compact ASCII JSON. The input limit
applies to the template before admission, to the resolved inputs and to the
schema's final payload. The compiler records each source once and checks
every referenced path against its declared output schema. Ordering-only
dependencies supply no data. Each reference gets an independent copy and
counts toward the same input limit. Copying stops when the budget is exhausted.
Oversized outputs fail before retention or downstream dispatch. Keep images and
point clouds in artifact storage and pass references; these limits do not bound
total process memory.

Resource quantities, priorities and timer budgets capture their base numeric
values before asynchronous scheduling. Numeric subclass hooks cannot interrupt
resource arithmetic or timer setup. Integral timeout values keep their JSON type
so existing durable submission identities remain compatible.

`context.report()` accepts JSON progress. Reports on the owning event loop are
delivered immediately; SDK-thread reports use a per-action bounded queue
(`max_pending_feedback_per_action=128` by default). Overflow drops the oldest
pending report and increments `NodeResult.feedback_dropped`. Late reports are
dropped. Required results belong in final outputs or the device protocol.
Invalid JSON and oversized reports also log and count as dropped feedback;
`report()` returns without interrupting the device handler or SDK callback.

Optional progress callback failures are logged and counted in
`feedback_dropped`; they cannot rewrite an action result or release its device
claims. A failed loop notification drops and counts the pending batch, then the
next SDK report retries notification. Repeated notification failures log once
until notification recovers. Completion flushes accepted progress, including
the remainder of an in-flight delivery batch, before the final state.

## Cancellation and diagnostics

Handlers can return an `ActionOutcome` to report execution failures without
raising inside asynchronous work:

```python
from orchestrion.workflow import ActionOutcome


async def grip(context, inputs):
    if context.cancel_requested:
        return ActionOutcome.cancelled(context.cancel_reason)
    observation = await device.close_and_wait(inputs)
    if observation.stop_unconfirmed:
        return ActionOutcome.unknown("gripper stop could not be confirmed")
    if observation.failed:
        return ActionOutcome.failed("gripper rejected the command")
    return {"closed": True}
```

`FAILED` and `CANCELLED` outcomes confirm that device work has stopped. `UNKNOWN`
keeps claims quarantined and makes the run `NEEDS_ATTENTION`. The engine records
the outcome before logging failures; logging errors cannot interrupt accounting.
Returning a normal JSON value still means success. An explicit
`ActionOutcome(NodeStatus.SUCCEEDED, output=...)` follows the same JSON budget,
schema validation and defensive copying. Failure diagnostic outputs are bounded;
an invalid diagnostic never changes `UNKNOWN` or releases its leases.

Built-in blocking, ticket and composite adapters return these outcomes for known
failures and cancellations. Existing adapters that raise `ActionCancelled`,
`ExecutionUncertain` or ordinary SDK exceptions remain supported at the execution
boundary. The legacy `context.raise_if_cancelled()` and interruptible
`context.sleep()` retain their raising contract; return a cancellation outcome
after cleanup when writing new adapters. Synchronous definition/submission
validation and caller wait timeouts retain their existing exception contracts.

`run.wait(timeout=...)` only bounds the caller's wait. `Workflow(timeout=...)`
covers dependencies, resource queues and execution; `Node(timeout=...)` begins at
execution. Expiry stops admission and requests cooperative cancellation. With
`FAIL_FAST`, node expiry stops sibling admission before cleanup finishes.
Cancelling a run removes its ready nodes directly from the relevant queues.
Priority and arrival order still determine the next waiter for each resource.

Claims stay held until adapters confirm completion. An unknown outcome records
`UNKNOWN` and quarantines claims. Neither command acceptance nor cancellation
acceptance proves physical termination. After external reconciliation, call
`engine.confirm_quiescent(run.operation_id(node_id), evidence="...")`; the
historical result remains `UNKNOWN`.

`stop_timeout` on the engine bounds stop acknowledgement; a node override takes
precedence, and `None` inherits the engine default (unbounded). Expiry marks the
node `UNKNOWN` without cancelling its adapter or releasing resources. A draining
adapter keeps its concurrency slot and must exit before reconciliation.
`aclose(timeout=...)` bounds the combined wait for runs and draining adapters after
issuing stop requests. A timeout keeps active claims held; call it again to await
cleanup.

Use `run.explain(node_id)` for dependency, concurrency, resource, queue, stop or
quarantine blockers. `engine.scheduler_snapshot()` shows counts, owners, queue
heads and errors without device calls. A scheduler fault closes admission,
fails unstarted work and requests running work to stop; cleanup still retains
claims until confirmed quiescent. Failure while admitting a successor also stops
the remaining graph and logs the error, committing already confirmed outcomes
even when queue preparation fails. Durable recovery sees consistent final states.
Cancellation callback failures log and leave the remaining scope notifications
and owned transport cleanup running until they finish.
Scheduler and completion faults log inside their owned coroutines, including when
a task factory fails after eager completion.

## Submission identity and retention

`submit(workflow, idempotency_key="cycle-42")` returns the original retained run
for identical submissions, including failed or cancelled results. Changed
execution snapshots raise `ValueError`. Validation happens before reserving a
key; replay does not restart deadlines. Retrieve handles with
`engine.get_run_by_key(key)`.

Fingerprinting encodes nodes in compiled order. It groups wide arrays and
objects into smaller batches, preserving the exact version 1 JSON bytes for
submission keys and nested workflow versions. This reduces temporary
allocations without imposing a new size limit. Sorting still needs the
keys of one object, and a large string is encoded in full.

Admission rechecks engine state, capacity and key ownership after validation,
retiring completed runs and creating the new handle. If a cleanup callback
submits the same key first, the original caller gets that handle for an
identical workflow or a conflict for a changed one. Failed initial queue
preparation rolls back admission and its key. If a task factory submits
more workflows and then fails to start their scheduler, the engine closes
admission and fails those pending runs. Their handles and keys remain
available for inspection. If a worker has already started, the engine
continues tracking the worker, its handle and its resource claims.

`max_idempotency_keys` defaults to 1024. Explicitly use
`engine.prune_idempotency_keys(keep_last=...)` to forget settled keys. Active and
unreconciled runs are preserved. A key becomes eligible only after both run
completion and the last required confirmation, in either order. The scheduler
reports the eligible count without scanning completed history. Pruning walks
submission order until it finds enough eligible keys to remove. It remembers
the position of each protected key it passes. When one becomes eligible, a
priority queue restores its original place ahead of newer entries, even if
confirmations arrived out of order. Other protected keys stay out of the
search. If every queued key is eligible, the engine skips individual handle
checks. The engine detaches the entire
batch before releasing old handles, so cleanup callbacks can safely reuse
a removed key. Reusing a pruned key allows the command to execute again.

For an unkeyed run, the engine keeps outstanding claims until confirmation.
Once the complete result is durable, dropping the handle lets Python reclaim
the payloads even while claims remain. Keep the handle for in-memory events,
including later confirmations, or use `journal.get_run(run_id)` for the stored
results. Without a journal or after a failed write, the engine retains the
unresolved run until its last operation is confirmed.

Set `Action(..., version="driver-v2")` when capability semantics change. Versions
participate in submission identity; handler implementations are not hashed.
The engine uses the underlying text of string subclasses for submission keys,
node IDs and references, resource names, action names and versions, and
reconciliation evidence. A custom SQLite adapter on a subclass can no longer
change these values on disk. Failure policies and journal modes also use the
underlying text. Pass the string returned by `run.operation_id(node_id)`
when confirming an operation.

SQLite text columns require UTF-8. Durable node IDs, action names and versions,
submission keys and reconciliation evidence containing surrogate code points
raise `ValueError` before the write. You can correct the input and retry on the
same engine. Diagnostic messages instead escape these code points as visible
text such as `\udcff`, so an undecodable filename cannot erase a confirmed
outcome or prevent an unknown result from being recorded.

The submission key and fingerprint must either both be absent or both be
nonblank text. An invalid pair blocks recovery and remains protected from
pruning. Use the run ID in the error to inspect `journal.get_run(run_id)`.
If an older adapter converted a key to a different valid string, verify the
stored key before retrying. The journal cannot infer its original spelling.
Recovery rejects duplicate resource names in stored claims because choosing
one of the conflicting quantities could undercount occupied capacity.

## Durable execution and device tickets

Run `python -m examples.durable_device_workflow` for a loopback HTTP example that
grips, releases, reopens its journal and replays without another device command.
Use `--journal /path/to/cell.sqlite3` to retain history and `--cycle-key ...` for a
new business cycle.

The application owns `SQLiteJournal`; keep it outside the engine context:

```python
with SQLiteJournal("cell.sqlite3") as journal:
    async with WorkflowEngine(actions, resources, journal=journal) as engine:
        run = engine.submit(workflow, idempotency_key="cycle-42")
        result = await run.wait(timeout=30)
```

Admission and dispatch intent commit before device I/O. Completed keyed results
replay across restarts. Interrupted dispatched operations become `UNKNOWN` and
keep their claims; unstarted nodes become `CANCELLED`. Recovery does not resume
the graph or resend actuator commands. Missing resources or insufficient capacity
reject startup. A callback that calls `submit()` during recovery gets
`RuntimeError` before any new operation is accepted. After engine entry,
normal submissions observe all recovered keys and claims. If recovery is
cancelled, close the journal and open a new engine and journal to retry.

During a synchronous journal write, callbacks that submit work, read the
journal or start a second write get `JournalInUse`. The same applies if a
feedback cleanup callback tries to confirm an `UNKNOWN` operation before its
outcome commits. Retry on the next loop turn. A callback can still call
`run.cancel()` to stop queued work immediately. The engine records cancelled
nodes after the current write, before `wait()` completes.

A journal write failure closes admission, blocks adapter entry
even for peers whose dispatch intents just committed, and requests cooperative
stop for active adapters. Inspect `journal_error` in the scheduler snapshot.
On restart, an intent without a durable result still requires reconciliation
even if the live engine blocked the adapter before it ran.

The final node results and the run outcome share a synchronous commit. A
one-node run without checkpoints therefore needs three commits for admission,
dispatch and completion. By default, independent operations commit their results
separately. If SQLite rejects only the final run update or its audit event,
a savepoint lets the journal retain confirmed results. Recovery derives the
outcome from those results. If the whole transaction rolls back, the previous
dispatch intent remains and recovery quarantines the operation as `UNKNOWN`.

For bursts of independent actions, `SQLiteJournal(path, result_batch_size=32)`
allows up to 32 consecutive successes in one run to share a commit. A partial
batch flushes by the next scheduler turn, before another engine journal write,
before entering an adapter for another run or when the run finishes. There is
no timer or open transaction while the batch fills. Dispatch intents and
checkpoints retain their synchronous barriers. A serial chain or a checkpoint
between each pair of results offers little opportunity to group writes.

**Recovery tradeoff.** A live snapshot can show success before the journal
does. If the process exits before a batch commits, every uncommitted intent
recovers as `UNKNOWN` and keeps its claims, even for an action that returned
success. Choose a size you can reconcile after an interruption. Leave
`result_batch_size=1` for immediate independent result commits. The setting
does not affect submission identity or how another process reads the file.

For example, suppose four independent operations have been dispatched and
the group size is two. A and B commit together. C succeeds, then the process
exits during D before the next flush. Recovery keeps the results of A and B
and marks C and D `UNKNOWN`. If D had committed a checkpoint before the exit,
that write would have flushed C first. Only D would need reconciliation.

Use a local filesystem and one journal/engine per device domain. The journal
holds an exclusive lifetime lock; retain its `.owner` sidecar while alive and do
not inherit connections across `fork`. Automatic journal mode uses WAL/FULL on
SQLite versions with the WAL-reset fix, otherwise rollback/EXTRA. `"delete"`
forces rollback; explicit `"wal"` requires the fix. Use SQLite backup APIs for
live backups. Synchronous commits run on the event loop; storage is not real-time.
Close and drain the engine before closing the journal.

The first open of an older version 1 journal builds two partial indexes. Allow
time for a one-time scan of the runs and nodes tables. The file stays at version 1.
Files with an earlier run-ID recovery index rebuild that index once in a
transaction. The smaller index stores each matching run's node count and row ID.
Later restarts read retained runs and their nodes in at most two queries.
The journal orders row IDs before fetching run headers and node payloads.
This preserves submission order for key pruning and node order for results.
When the selected run IDs fit SQLite's parameter limit, the node query
reuses them directly. Larger histories repeat the indexed selection.
Recovery validates each selected node before writing. For an unkeyed run,
the engine counts outcomes as it reads and retains only the information needed
to reconcile outstanding operations. All results and checkpoints remain
available through `journal.get_run(run_id)`. Interrupted nodes in the same run
that shared a prior state receive the same recovery completion timestamp.
On restored keyed handles, `run.events()` builds the requested `recovered` events
from the terminal results. They share the timestamp of that run's recovery.
Later reconciliation events continue the sequence and count toward the same
in-memory limit.

`journal.get_run(run_id)` reads results, tickets, claims and reconciliation
evidence. `journal.events(run_id, after=0)` returns events for that run with a
sequence greater than the cursor. Durable sequence numbers span the database.
Other runs can account for gaps. Since `finished` now commits with the last
`settled` event, it can appear earlier relative to events from concurrent runs.
Use the last returned sequence as the next cursor.

The journal's `max_events_per_run` limits durable events separately from in-memory
events. Progress stays in memory. Each append trims only that run, so changing
the limit on reopen takes effect for a run when its next event commits.
Late checkpoints and reconciliations reuse that run's event count until its
last outstanding operation is confirmed. A rollback discards cached counts.
If trimming removes fewer rows than required, the associated write fails.

Engine key pruning commits the entire batch in one transaction. Both journal
modes group larger removals into updates of at most 256 keys, subject to
SQLite's parameter limit. If any key fails to clear, the whole batch stays
available for replay.
`journal.prune_completed_runs(keep_last=...)`
retains the newest eligible runs by submission order. It looks up completed
unkeyed records directly and checks their operations against the recovery
index. It preserves unresolved operations, including unknown outcomes without
both a finite reconciliation timestamp and nonblank evidence. SQLite may
reuse the freed pages without shrinking the database file.

For ticket devices, implement async `OperationBackend.submit/query/cancel` and
bind `TicketAction(backend)` as the action handler. It sends
`context.operation_id` as the protocol key, persists accepted tickets with
`context.checkpoint()` and polls for final results. Submit is never retried
automatically. Lost submit responses, unavailable results and missing stop
confirmation become `UNKNOWN`. Tickets use the same plain text for checkpoints,
queries, cancellation and receipt matching. An opaque ticket must survive JSON
encoding and decoding unchanged. A blank ticket or a literal pair of surrogate
code points leaves the operation `UNKNOWN` without a checkpoint or query.
Normal Unicode characters are valid. A receipt for a different ticket cannot
release the lease. The engine reads action and operation status labels as
plain text before looking up the corresponding enum.
An SDK's custom equality check cannot turn `unknown` into `succeeded`.
Error messages retain their underlying text across journal writes.
Backend I/O must be bounded. Checkpoints replace previous metadata and have a
64 KiB compact ASCII JSON limit. A draining adapter
can persist a late ticket without changing the outcome or releasing its lease.

RPC helper tasks close rejected coroutines and drain accepted work before
returning an error outcome, including when cancellation interrupts cleanup again.
An unstarted submit task is a known failure with no device effects; a factory
failure after submit started remains `UNKNOWN`. Accepted tickets returned during
timeout or native cancellation cleanup are checkpointed before stop confirmation.
A final query observation can confirm stop when it matches the ticket and the
transport finishes cleanup within the stop budget. A failed cancellation RPC can
be retried idempotently.

## Composite capabilities

`workflow_action(name, inner_workflow, actions, resources)` wraps a fixed DAG as
one action. It reserves each listed resource's full capacity before any inner
step and keeps continuous ownership. Inner steps follow their own dependencies
and capacity constraints; an unknown step quarantines the whole scope.

The scope compiles its plan once, when `workflow_action()` computes the
action version. It reuses those steps and template bindings on every call.
Each invocation still has its own scheduler, inputs and results. The engine
validates bound inputs before each step. To change a fixed plan or rerun
custom template hooks, build a new scope.

Cancellation reaches nested scopes synchronously through loop-local callbacks;
it does not depend on starting a forwarding task. Deep nesting uses an iterative
dispatch queue. Inner handlers recheck parent cancellation before device entry,
and callbacks are released when the scope finishes. Repeated native cancellation
of the outer adapter still waits for every inner handler to exit. A stop deadline
can publish `UNKNOWN` while that cleanup continues; the outer worker remains
counted and reconciliation remains blocked until cleanup finishes.

Completed inner contexts ignore late progress, including SDK snapshots that
overlap completion. Successful progress reuses its first captured SDK snapshot
when mirrored through nested scopes; each context retains its own limits and drop
accounting. Scoped checkpoints reuse the delegate's first captured JSON
snapshot. A rejected parent checkpoint leaves the accepted accumulator unchanged,
so an oversized update cannot poison later valid updates. Recovery data stays
available during draining and is released when the scoped adapter actually exits,
even if the SDK retains its old context.

The output contains `nodes[step_id]` with `status`, `output` and `error`. Use
`run.operation_id(node_id)` for encoded scoped IDs. Inner plans, action versions
and limits contribute to the composite version. Bind parameters when constructing
the inner graph; dynamic node inputs are not supported. Outer concurrency counts
composites and inner concurrency counts steps. Use shared resource claims to
enforce aggregate capacity across scopes.

## Runtime probe

Run the bounded, hardware-free probe on Python 3.12 to include eager cancellation:

```bash
python -m examples.benchmark_workflow_runtime --counts 512 2048 --repeats 3
```

It prints JSON with median validation/preview times for static inputs and output
references, cancellation callback delay and cancellation processing time, graph
execution with zero or 64 other waiting runs, with and without workflow deadlines,
and the number of SDK feedback and checkpoint captures. The queued cancellation
probe measures cancelling 192 one-node runs while a larger graph waits for a
shared resource or concurrency slot. It also measures eager
graphs that run to completion without cancellation. Node construction is outside
the validation measurements; graph submission and execution times are reported separately.
Zero-waiter probes also report time through engine draining, including worker done
callbacks that can follow an eager run's final result. It starts no worker pool
or network service. Use the same script, parameters and environment for paired
comparisons; these synthetic workloads do not predict device latency or general
application throughput.

## Journal benchmark

Measure a series of no-op workflows and repeated restarts of their journal.
Start small on disk because the probe uses real synchronous commits.

```bash
python -m examples.benchmark_workflow_journal --runs 16 --nodes 8 --keys 4 --events 1000 --repeats 5
python -m examples.benchmark_workflow_journal --runs 7 --nodes 128 --result-batch-size 32
python -m examples.benchmark_workflow_journal --runs 64 --nodes 1 --keys 64 --prune-batch-size 16
```

The first `--keys` runs have distinct idempotency keys. The remaining runs leave
unkeyed history. The report gives the time to create the journal, median time
from submission through `run.wait()`, median time from opening the existing journal
through engine entry, and peak Python allocations during a separate restart.
The peak is `null` when allocation tracing is already active. Use the same Python,
SQLite, temporary filesystem and journal mode for comparisons. A memory-backed
temporary directory can isolate CPU costs but cannot measure durable storage
latency. For a disk comparison, run the second command with both
`--result-batch-size 1` and `--result-batch-size 32`.

Use `--prune-batch-size` to time removal of settled keys after the restart
measurements. The third example removes four groups of 16 keys. The report's
`prune_batch_seconds` is the median per group, including the SQLite commit.
The probe leaves any incomplete group in place and reopens the journal to
check the retained count. Omit the option or set it to zero to skip pruning.
