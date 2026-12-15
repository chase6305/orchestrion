# Changelog

## Unreleased

- Protect SQLite commits from reentrant journal operations. Reject a lost
  dispatch transaction before adapter entry and record callback cancellations
  after the outer write.
- Keep admission closed during SQLite recovery, including reentrant callbacks
  and eager scheduling. Release journal ownership on context exit after a
  cancelled recovery.
- Respect keys claimed by a callback during workflow admission. Prevent
  duplicate in-memory dispatch and SQLite key conflicts during run cleanup
  and handle creation.
- Capture dynamic output paths before admission and bind outputs directly
  into the bounded input copy. Stop at the first oversized binding.
- Collect distinct output sources while copying workflow inputs. Skip a
  second byte count for unchanged literals and ignore ordering-only
  dependencies when preparing input data.
- Hash workflow submissions in small batches. Existing durable fingerprints
  and nested workflow versions remain compatible.
- Look up unkeyed history directly during SQLite pruning. Use the recovery
  index to find unknown operations in wide workflows. Reuse selected IDs
  to avoid checking old reconciliation evidence twice on restart.
- Report the count of prunable workflow keys without walking completed runs.
  Count a key once even when the final confirmation arrives inside its
  completion callback. Skip previously checked protected keys and the
  retained tail when pruning old keys.
- Detach pruned submission keys together so handle cleanup can safely reuse a
  key from the same batch, including after a durable commit.
- Capture the current action of a workflow node subclass before checking its
  schema, version and claims. Avoid copying bounded input trees twice while
  preserving isolation from validators.
- Reject invalid UTF-8 in durable identifiers and evidence before writing to
  SQLite. Escape undecodable diagnostics so they cannot prevent a result commit.
- Isolate templates retained by input validators before computing submission
  fingerprints. Reject oversized rewrites before admitting any node.
- Apply the input byte limit while copying bound outputs, so repeated references
  can fail early without materializing the entire expanded payload.
- Use plain SDK tickets, status labels and error text for remote confirmations
  and journal records. Ignore custom string comparisons that could release the
  wrong lease or treat an unknown outcome as a success.
- Match resource names, references and JSON text across replay. Reject duplicate
  JSON keys and nonfinite numbers before changing interrupted runs on restart.
  Keep an operation unknown if JSON decoding would change its device ticket.
- Recover interrupted nodes together by run and prior state, with one completion
  timestamp per group. Keep only outstanding lease information in memory for
  restored unkeyed runs. Allow completed unkeyed handles to be collected once
  their results are durable, while preserving unresolved claims.
- Add opt-in SQLite `result_batch_size` for concurrent successes in one run.
  The default remains one. Larger batches can leave more operations requiring
  reconciliation if the process exits before commit.
- Block adapter entry after a journal write fails, including peers released by
  the same dispatch commit before the engine's stop callback runs.
- Preserve submission keys, operation identity and reconciliation evidence
  when an SDK string subclass has a custom SQLite adapter. Block recovery and
  preserve records with missing or unusable submission keys or fingerprints.
- Commit the last SQLite node results and run outcome together. Keep confirmed
  results when only the final run update fails. Prevent feedback cleanup from
  cancelling an already terminal run or exposing an incomplete durable result.
- Trim SQLite audit history without scanning retained events on each append.
  Reuse counts across late checkpoints and reconciliations, and roll back
  incomplete evictions. Encode checkpoint data once for both journal records.
- Reuse repeated text when reading SQLite events. Copy retained results and
  in-memory events without revalidating the structure of each JSON tree.
  Keep deep outputs and checkpoints readable across Python versions when
  the local JSON decoder accepts their nesting.
- Add two partial indexes to version 1 journals and batch restart reads.
  Reuse immutable resource claims across adjacent results while keeping
  reservations independent. Build recovered events on demand and protect
  unresolved operations with missing leases or reconciliation data from pruning.
- Store workflow dependency counts and successor lists only where edges exist.
  Skip graph traversal allocation when leaf nodes complete.
- Remove cancelled workflow nodes directly from dispatch and resource queues.
  Group removals by queue, release cancelled definitions and bound heap growth.
  Keep dispatch accounting coherent during feedback cleanup and journal failures.
- Checkpoint accepted device tickets returned during native cancellation cleanup
  so the adapter can request stop and confirm the device outcome. Preserve
  matching final query results received during cancellation within the stop budget.
- Bound workflow scheduling turns so eager action bursts yield to cancellation
  and timers; reuse the starting scheduler for reentrant follow-up submissions.
- Retire completed graphs without scanning unrelated waiting adapters, and reuse
  stable output-reference scans during validation while rechecking custom schemas.
  Recompile schema-rewritten bindings before dependency and cycle checks.
- Release quiescent node contexts during long graphs while preserving feedback
  counters, draining adapter accounting and late ticket checkpoints.
- Roll back failed initial queue preparation, recheck admission after input
  preparation, and retain real worker owners after partial task-factory failures.
  Completion queue faults log and stop pending work while committing confirmed
  outcomes so durable recovery stays consistent.
- Capture primitive resource quantities and timer budgets before asynchronous
  arithmetic; preserve integral durable fingerprints. Isolate native cancellation
  raised by log sinks and SDK exception formatters from operation accounting.
- Ignore completed inner nodes' late progress, isolate rejected scope checkpoint
  updates, capture successful SDK progress and checkpoint data once, and release
  checkpoints after scope cleanup.

- Log and drop invalid or oversized optional workflow progress instead of raising
  into device handlers. Count these reports and contain cancelled progress sinks
  without changing action outcomes or releasing uncertain device claims.
- Drain nested workflow cleanup through repeated adapter cancellation; keep the
  outer worker counted and block reconciliation until all inner handlers exit.

- Drain owned remote RPC and cancellation-monitor tasks through startup failures,
  timeouts and repeated caller cancellation. Close rejected coroutines, recover
  tasks created by failing factories, preserve late accepted tickets and distinguish
  unstarted submission failures from uncertain device effects.
- Keep interrupted blocking SDK calls in engine accounting until they exit. Apply
  stop-confirmation budgets to adapter interruption, and keep their concurrency
  slots and resource claims quarantined while draining.
- Isolate optional feedback callback and notification failures with logged return
  paths. Count lost reports, recover notification delivery, flush in-flight batches
  in order during reentrant completion, and release retired scalar values outside
  queue locks. Scoped contexts forward cancellation to their owning context.

- Return explicit `TaskFailure` and `ActionOutcome` values for asynchronous
  failures, cooperative cancellation and uncertain device states. Built-in task,
  blocking, ticket and composite adapters contain SDK errors; workflow UNKNOWN
  outcomes continue to quarantine resources, including with invalid diagnostics.
- Log and return `False` from rejected function-task submissions and `-1` from
  rejected `TaskPilot.call_srv_async()` submissions without consuming request IDs
  or idempotency keys. Accepted inline failures remain queryable and return True.
- Preserve confirmed cancellation through task response envelopes and pilot
  results. Keep gripper wait timeouts as failures while cancelling their motion.
- Keep completion and resource accounting independent of log-handler failures;
  format threaded SDK errors once and log changed polling errors without floods.
  Durable dispatch barriers return commit errors instead of failing waiter futures.
  Motion input copy failures log and reject before allocating any movement IDs;
  failed robot workers still cancel queued motion when log handlers fail.

- Validate and capture mutable motion synchronization options before admission;
  share bad completion snapshots across dependent requests within each pass.
  Contain pilot scheduler failures, close admission, cancel local pending results
  and attempt all device cleanup even when logging fails.
  Log changed transient main-state query errors and reset suppression on recovery.
  Capture plain scalar request identifiers and priorities before asynchronous
  admission so subclass hooks cannot fail after reserving an ID.
  Avoid waiting on the lifecycle lock when an inline callback initializes a pilot
  that an external caller is stopping and joining.

- Reduce JSON snapshot overhead with direct string encoding and one-pass
  dictionary copying. Count actual copied entries and ignore custom string lengths
  when enforcing workflow payload budgets.
- Reduce resource queue scans when cancelling workflows.
- Skip workflow key-retention scans when the total is already within the limit.
- Clear ready queues once when closing all workflows, while retaining active
  workers and their resource ownership until they finish.
- Avoid building unrelated resource-owner lists during node wait diagnostics.
- Return immediately when workflow event cursors are already current.
- Avoid copying the final SDK feedback batch while preserving bounded queues,
  drop counts and event-loop yielding.
- Scan only recent workflow events for incremental reads, preserving chronological
  order and defensive copies. Return completed results without timeout waits.
- Correct the Viser pick-and-place payload fit, grasp width and approach/lift
  paths; replace the README recording with the corrected runtime sequence.
- Reduce scheduler and snapshot overhead with linear motion-wait scans, cached
  cancellation history, targeted JSON copies and smaller pending-status allocations.
  Reuse normalized claims and batch durable event-history trimming.
- Reuse owned feedback/checkpoint JSON internally while preserving isolated public
  reads. Check final schema payloads and failure diagnostics for finite JSON,
  isolation and byte limits.
- Release retired SDK values outside locks. Stop failed robot workers, cancel local
  trajectories and preserve cancellation history across explicit restarts.
- Validate copied telemetry, metadata, schema choices and SDK request/motion IDs
  before use. Clarify synchronization, segment endpoints and result retention.
- Share finite timing checks, normalize `Fraction` delays and preserve long wait
  deadlines. Reject unsupported native waits before queue or lifecycle changes.
- Report unbound threaded adapters offline and prevent SDK status fields from
  overriding executor binding.
- Honor gripper cancellation during preparation and move-ID publication; cancel
  accepted dual-arm gripper moves when their waits fail.
- Batch concurrent durable dispatch intents and graph-stop results atomically;
  interrupt remote queries on cancellation and reject inconsistent recovery leases.
- Add optional SQLite workflow journals with committed dispatch intent, durable
  keyed results/checkpoints, conservative hard-exit recovery, exclusive ownership,
  reconciliation evidence and explicit retention. Storage faults close admission.
- Add `TicketAction` and typed asynchronous operation backends; distinguish command
  acceptance, final completion and cancellation confirmation without actuator retries.
- Compose fixed DAGs into resource-scoped capabilities with `workflow_action`,
  hierarchical operation IDs, inner concurrency and versioned execution identity.
- Add action versions, independent stop-confirmation deadlines, draining-worker
  accounting, late ticket checkpoints and opt-in JSON byte limits. Escape operation
  ID components and expose `WorkflowRun.operation_id()` for safe reconciliation.
- Demonstrate durable resource-scoped execution against the loopback HTTP device,
  including restart replay without duplicate commands and lost-response recovery.
- Avoid quadratic choice membership checks during schema construction while
  preserving candidate validation, nested constraints, and defensive copies.
  Add a reproducible scalar/composite enumeration benchmark.
- Validate known input fields and composite choices even when a workflow node
  contains output references; reject invalid plans before any device action and
  recheck resolved values before dispatch. Add binding-independent template validation.
- Distinguish nested JSON booleans from numbers in object/array schema choices.
- Consolidate regression files by behavior, share backend/schema cases through
  parametrization, and replace sleep-based task checks with bounded completion
  signals. Verify queued cancellation actually prevents device dispatch.
- Add nested object/array schemas with element types and length bounds, reuse
  scalar validators, and preserve precise field paths in validation errors.
- Validate declared workflow output schemas before success, reject statically
  impossible output references during compilation, and expose result contracts
  to planners. Invalid vision results cannot dispatch dependent arm commands.
- Add contracts to the simulated multi-device cell and reject future-dated as
  well as stale visual observations before manipulation.
- Bound SDK-thread feedback queues, batch loop notifications, retain recent
  progress on overflow, and expose dropped counts in node results and diagnostics.
- Supervise unexpected scheduler exits, block queued adapters before device I/O,
  release unstarted reservations, and drain active operations independently of the
  scheduler task while preserving uncertain resource ownership.
- Deduplicate explicitly keyed workflow submissions against their compiled input
  snapshots; retain original outcomes with bounded key admission and explicit
  pruning that protects active and unreconciled operations.
- Explain dependency, concurrency, resource queue and stop-confirmation waits;
  expose scheduler counts, resource owners and submission retention diagnostics.
- Add whole-workflow execution budgets covering dependency and resource waits;
  preserve device claims during timeout cleanup and stop fail-fast admission as
  soon as a node deadline expires.
- Prevent late cancellation from rewriting completed workflow success, suppress
  cancelled SDK calls still waiting in an executor queue, and reject action waits
  or shutdowns that would wait on their own engine.
- Recover workflow resource accounting after task startup failures or worker
  interruption, isolate malformed SDK exception messages, support thread-safe
  feedback, and consume late executor failures after an interrupted await.
- Add experimental `orchestrion.workflow` for heterogeneous DAG execution, planner
  proposals, output bindings, mandatory action resource claims, capacity scheduling,
  cooperative cancellation, and quarantine/reconciliation of uncertain operations.
- Add a simulated arm, gripper, fixture, speech, vision, and mobile-base workflow,
  plus an architecture and migration design separating planning from execution.
- Apply priorities consistently across immediate and ready motion-synchronized
  requests, collect inline results before eviction, and avoid repeated full polling
  while admitting a backlog. Idle schedulers now wait for notifications.
- Isolate malformed, missing, mismatched, and unreadable device responses so an
  adapter failure does not terminate the scheduler or leave a request running forever.
- Fix cancellation/pruning races and delegate cancellation outside the shared
  state lock while preserving completions that arrive during cancellation.
- Retain every result needed by a grouped wait, validate all IDs before waiting,
  and maintain request status counts without scanning the full history.
- Reject overlapping scheduler/polling restarts and requests prepared across a
  stop/restart boundary; allow callbacks to stop their own pilot or robot without
  joining themselves or deadlocking with an external shutdown.
- Allocate robot move IDs atomically with queue admission, reject malformed
  trajectories, and preserve completed IDs across modular-robot restarts.
- Add main-move cancellation history to `ReducedRobotState` and propagate stopped
  main movements to synchronized service requests. Preserve submodule cancellation
  outcomes when later movements finish.
- Remove quadratic sparse-ID history copying and pending-future scans from thread
  pool submission and bounded response retention; add reproducible microbenchmarks.
- Retain inline failures and report concurrent inline calls as pending until done.
- Stop zero-delay retries and prevent old invocations from resuming retries after
  restart; preserve exponential-delay behavior at extreme numeric ranges.
- Keep integer schema bounds exact and snapshot field constraints at construction.
- Validate malformed network commands and body lengths, close command admission
  before server shutdown, release sockets on startup failure, and return defensive
  operation snapshots.
- Preserve main motion queued before simulated-robot initialization, roll back
  failed worker starts, and use constant-time deque removal for submodule queues.
- Keep health snapshots JSON-compatible when one adapter returns invalid metadata.
- Test installations with and without Viser, fail on unhandled background-thread
  exceptions, and smoke-test built wheels in isolated CI environments.

## 0.2.0

- Add unified request status, results, waiting, cancellation, and timelines.
- Add event-driven scheduling with compatibility polling.
- Add `SimulatedRobotTask` and a hardware-free pick-and-place example.
- Make function-call result storage and cancellation thread-safe.
- Add Python 3.9/3.12 CI, Ruff checks, and expanded lifecycle tests.
- Add submodule movement IDs, state queries, completion waits, and cancellation.
- Make the Viser gripper plan from its current position and report real completion.
- Preserve gripper command order under concurrent execution and validate commands
  before motion is queued.
- Add FK-aligned pick/place markers and payload attachment/release visualization.
- Add eight focused Viser demos, including interactive controls, timelines,
  motion trails, and a gripper cancellation/reversal lab.
- Roll back partially initialized task sets and reject non-finite timing inputs.
- Reject malformed trajectory endpoint lists instead of crashing scheduler threads.
- Keep `TaskPilot.stop()` bounded when running callbacks ignore cancellation.
- Add safe pruning for terminal request history and retained task responses.
- Snapshot queued request content and harden task stop/restart behavior.
- Reject overlapping modular-robot DOF ranges and invalid wait timing values.
- Honor main-trajectory intervals and wake movement waiters on state changes.
- Make modular/Viser synchronization event-driven and isolate marker FK state.
- Reject non-finite or non-numeric initial joints and trajectory values.
- Make initialization rollback transactional across robot, tasks, callbacks, and threads.
- Clear pending robot trajectories on stop so restart cannot execute stale motion.
- Isolate failing state/completion observers from scheduler worker threads.
- Ensure callback cleanup failures cannot skip task or robot shutdown.
- Make Viser demos wait for a browser, remain open by default, and report phases.
- Add a consistent camera/world frame and replace the abstract trail with EE FK.
- Hide payload props from demos that do not perform grasping.
- Add direct-script support and a unified `python -m examples.viser` launcher.
- Add TaskPilot peripheral-status APIs and live gripper health in the Viser GUI.
- Isolate peripheral monitoring failures so one offline device cannot stop a snapshot.
- Add a JSON-compatible system health snapshot for dashboards and health endpoints.
- Add context-managed lifecycle helpers and protect the service registry from mutation.
- Normalize device health/freshness and add a callable adapter plus multi-device example.
- Add revision-based health change waiting for event-driven monitoring clients.
- Add a generated multi-device orchestration illustration to the README.
- Add a reference-style architecture infographic and refresh the Mermaid source map.
- Add opt-in bounded retry/backoff for idempotent callable peripheral services.
- Add `PollingTask` for cached continuous telemetry and sensor health reporting.
- Add shared-deadline multi-request waiting and service-filtered bulk cancellation.
- Serialize concurrent TaskPilot initialize/stop lifecycle calls.
- Add stable integer priorities for queued and motion-synchronized requests.
- Add service-scoped idempotency keys for safe command retransmission.
- Add side-effect-free service discovery with capabilities and adapter metadata.
- Add declarative command schemas with validation before device I/O and discovery metadata.
- Refresh the Viser presentation with a dark control panel and real runtime capture.
- Cap Viser gripper rendering at 60 Hz so fast headless demos remain reliable.
- Expose Viser gripper commands, units, and position range through service discovery.
- Replace the static Viser preview with a compact recording of the real demo 02 workflow.
- Add a ticket-based HTTP device demo with long-poll response waiting, health
  discovery, transport retries, and end-to-end idempotency.
- Harden the network demo with server-side command validation, HTTP 409
  idempotency conflicts, bounded client settings, and remote timeout cancellation.
- Add a reusable dual-arm simulation runtime, three collaboration demos, shared
  workspace reservation service, and shared-deadline multi-submodule waiting.
- Add coordinated dual-arm abort behavior so a cancelled arm stops its moving peer.
- Add a dual-arm remote-inspection demo that overlaps arm retreat with a ticketed
  HTTP quality-service request.
- Add TaskPilot service synchronization against individual submodule move IDs,
  including cancellation propagation from the associated movement.
- Add an event-driven dual-arm health monitor demo based on monotonic revisions.
- Let all six dual-arm workflows run with `--viser`, using two live UR5 models
  and a shared-zone, gripper, and orchestration-event status panel.
- Refine dual-arm Viser poses with mirrored UR5 motion anchors, presentation
  pacing, live workflow phases, and an animated handoff payload.
- Record every dual-arm Viser workflow for offline replay with play, pause,
  restart, timeline scrubbing, speed selection, auto-play, and looping.
- Save and load versioned dual-arm replay JSON files without initializing robot,
  peripheral, or network services during playback.
- Add a complete dual-arm handoff-and-place production cycle and enrich the Viser
  cell with robot pedestals, labeled input/output stations, and output payload state.
- Replace hand-positioned dual-arm props with FK-derived input, handoff, and output
  locations, using UR5 pose anchors whose handoff endpoints agree within 2 mm.
- Constrain UR5 handoff orientation as well as position and replace symbolic
  end-effector blocks with animated two-finger grippers around the payload axis.
