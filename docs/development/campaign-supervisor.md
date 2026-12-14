# Supervised task development

Each supervisor owns exactly one scene. Start a new root for a different scene; never carry over its queue, jobs or experience. One Stage 3 run still develops **one entire task**. The persistent supervisor is an event-driven role, not an always-open model conversation: accepted evidence, the published graphs, its ordering and active assignments live in the campaign journal. Model requests, media, visible transcripts, tool calls and timing are archived under the supervisor root.

## Run and stop

Prepare one fresh board per scene using the existing `start_campaign init` with its approved Sequence and observations. Use the project Python from the repository root:

```bash
python -m roboeden.stages.skill_learning.start_campaign start "$BOARD" \
  --supervisor-root "$SUPERVISOR" --bind 127.0.0.1 --port 8082
```

By default this command starts a user service and returns the dashboard URL after the guardian, scheduling worker and independent listener are live. A failed guardian restarts outside the launching chat, adopts the matching worker lock, and leaves other seats alone. Use `--review-seconds 300` for five-minute checks. On a host without a user service manager, run `--foreground` under the deployment's process supervisor. Serve only its `public/` directory. Create `$SUPERVISOR/pause.request` to stop scheduling; this does not interrupt an already-running physical action. Remove it before resuming the same root. Never run two schedulers against the same campaigns. A legacy non-Sequence design or an already active legacy campaign uses `start --legacy-edge-campaign`. No Stage 3 product seed is changed.

On managed starts, the launcher forwards its configured HTTP(S), all-proxy and
no-proxy environment variables (both casings) to **this campaign only**. It
keeps the routing file private in the user's runtime directory and checks the
actual worker environment before reporting readiness. Set the required route
in the launching shell; no proxy address is built into the product. This
check does not guarantee upstream model availability.

For a nonphysical end-to-end check (new output directory required):

```bash
python -m roboeden.stages.skill_learning.supervisor.mock_check "$NEW_OUTPUT" "$BOARD"
```

It uses real model calls plus a synthetic lead/replay producer, including synthetic token receipts. Simulation mode cannot launch production leads. To inspect after a test, serve the output's public dashboard without starting a scheduler.

## Scheduling and ownership

Before either ranking policy sees a candidate, remove a selected route if one retained route in the same scene contains every one of its grounded actions in order. Extra intervening steps are allowed; repetitions need distinct matches. Compare the actual object IDs and canonical signed preconditions/effects, not action families, text similarity, incidental full-scene state, or a union of routes. State-neutral actions also require matching descriptions. Keep longer routes first; ties prefer an already assigned task, then the stable task name. Existing assignments and the official Imagine/Sequence evidence are not deleted. Coverage is a development-work filter, never evidence that a task passed L5.

The board records `covered_sequences.json`; the supervisor recomputes coverage on the selected paths after graph revisions and records `scene.covered_sequences` (covering task and one-based action positions). Excluded tasks do not enter capability labeling, ranking or dispatch.


For each scene version the supervisor inspects the initial image and all eligible routes. It supplies a reusable `method/family` label for each distinct (action description, ordered object references) pair. On a route change, preserve known labels and classify new steps. A family predicts an implementation match. A method match suggests a similar control strategy.

The host enumerates [compatible bundles](../../roboeden/stages/task_imagination/scheduling/batch_selection.py) that fill as many vacant seats as possible. Reserved and active tasks claim their unpublished families. A candidate is held if it shares an unverified merged edge, if a claimed family is its first unpublished family or covers at least half of its distinct unpublished families, or if one active Lead claims its entire remaining multi-method strategy. The same checks apply within a proposed batch. Stable operator fingerprints use verified endpoints, preconditions, effects and outcome kind.

The host measures downstream gain as the number of future task–family reuse opportunities unlocked by the selected bundle. It measures development cost as action steps with unpublished families. It measures parallel overlap by summing family and method Jaccard overlap within the bundle and against active routes. The host normalizes all three objectives across feasible bundles and gives the Agent the nondominated options to maximize gain, simplicity and diversity. The Agent selects a single bundle and explains the trade-off. The host records every reservation in that batch together before dispatch.

Publication, pause and route revision update the evidence for the next decision. Existing Leads keep their assignments. Pauses release claims. Only independently verified published skills qualify for reuse. The journal records the selected bundle, its three scores, and the Agent's reason. The dashboard displays the latest decision.

To replay the historical per-seat baseline **without launching any Stage 3 process**, run `python -m roboeden.stages.skill_learning.supervisor.replay_ranking BOARDS NEW_OUTPUT` from the repository root. BOARDS contains one unstarted board per scene. Optional `--replay-from PRIOR_OUTPUT` reuses fingerprint-matched supervisor responses offline. Only replay roots receive hypothetical publication events. Results include every cold seat, the remaining queues, and a before/after probe (default: the ts001 bus-storage task). Where the probe is not selected naturally, a separately labelled cold intervention isolates its effect.

- **Supervisor**: [capability labelling](../../roboeden/services/prompts/campaign/supervisor/label_families.md.j2), [joint selection](../../roboeden/services/prompts/campaign/supervisor/select_bundle.md.j2). Defaults to GPT-6.2 Astra high.
- **Local Sequence agent**: [prompt](../../roboeden/services/prompts/campaign/local_sequence/system.md.j2), [guidance](../../roboeden/services/prompts/campaign/local_sequence/guidance.md). Inherits the configured joint Sequence model and effort. Its only MCP applies a host-scoped splice, validates the full derived scene and returns the graph digest. The agent cannot replace another task, the scene initial state or an unrelated path. Graph numbering may change. Publication and ranking use persisted revisions.
- **Stage 3 Robotics Lead**: the official isolated launcher starts the lead. The mandatory dedicated trusted chat only performs desktop binding, startup and tracing; it is not a second development planner. No edge contract, graph, ranking, object predicates or PDDL packet is copied into the lead's run. `assignment.json` has exactly `task` and `sequence: [action description, ...]`. Operational instructions are separate.

## Single-task Stage 3 handoff

The [support Stage 3](../../roboeden/stages/skill_learning/practice/README.md) owns the [Lead prompt](../../roboeden/stages/skill_learning/practice/prompts/lead.md) and [complete protocol](../../roboeden/stages/skill_learning/practice/protocol.md). Operational rules are not part of the natural-language task. A name is exact and scoped by assignment fingerprint. A repeated action is represented by `{"name":"Lift the cup.","occurrence":2}`. Occurrence is within identically named actions, not a step number. The lead never needs a graph ID.

- `action_started`: exact action. Until reported, the current action is **unknown**.
- `action_attempt`: exact action and hashed trial evidence; include known planner/development usage. Not a completion verdict.
- `l5_started` / `l5_finished`: empty payload, scoped to the acknowledged assignment. Only an active independent full-chain test highlights every expected edge of the selected path. Individual action work or an accepted edit supersedes this scope; an L5 finish clears it without granting acceptance.
- `chain_change`: `operation` (insert/delete/replace), `before`, `after`, observed reason, evidence file, and `working_on` in the proposed new chain. Insertions specify `anchor: {"before":action}` or `{"after":action}`. Report one contiguous splice per acknowledgment. When only replay remains, set `working_on:null, phase:"awaiting_replay"`. A stale or ambiguous notification is rejected; the published graph remains in force.
- The client writes immutable files into `supervisor-outbox/`; the host returns acknowledgments and review requests in `supervisor-inbox/`. Report the next start/trial against the acknowledged sequence. Existing consumption stays attributed to the **old version and action name**. Task totals prefer real cumulative Codex usage deltas; per-action lead allocations inferred from timestamped starts are estimates. Missing usage stays unknown; unallocated costs stay visible.
- The independent trusted replay assessor writes `verified-replays/<job>/<id>.json` **outside the lead's run**. The supervised L5 submission invokes the independent host assessor. It attests the current assignment hash, environment, actual chronological host control receipts, instruction and explicit ordering requirements, C0, terminal observation and evidence hashes. The supervisor verifies the chain and records proven experience. A self-report, heartbeat, simulated verdict in a production campaign, failed trial or plausible sequence does not count. See the mock verifier for the executable wire format; never use it as a physical assessor.

## Health and recovery

An independent process audits the worker, bounded model requests, active lead runs and discovered trace threads every 600 seconds. It distinguishes open/ended turns, runtime evidence and accepted task progress. An ended child turn is not by itself a failed task. Missing progress produces a scoped investigation in the lead's inbox and a durable alert. If the supervisor worker exits it is restarted; a wedged worker is terminated and recovered without terminating isolated leads. Ambiguous launch outcomes and physical work are **never blindly replayed**. An absent lead with no unambiguous safe continuation stays open and requires intervention. The watchdog service itself needs a running host (use a service manager for host reboot recovery).

The dashboard refreshes its published state every five seconds. An active edge is a red dashed line, matched against the current task/path by exact language name and optional occurrence. Click the named action above the graph to focus it. A task with no start report has no speculative highlight; an accepted task loses its highlight. The underlying usage feed keeps old and new names and packet versions separate.

In the graph, developing tasks are bold, independently accepted tasks retain their original color at lower opacity, and queued tasks keep the default stroke. Shared geometry stays bold if any visible owner is active and fades only if all visible owners are accepted. L5 marks the entire assigned path with the same red dashed stroke as other leads’ active actions. No status text is added to the graph canvas.

The task chart updates on publication, one cumulative token series per task. Its default axis is distinct operators with an evidence-backed Lead development completion in that task, not the number of starts or an L5 verdict. The alternate axis shows distinct starts. The skill chart groups each completed versioned edge by the actual skill name in its closing controller receipt, not its start category or an earlier attempted skill. It plots the total tokens spent on that edge against the distinct operators completed across the scene before its first start. Incomplete edges and historical completions without a recorded closing skill are not plotted. Shared operators and retries count once. Neither chart imports seed skills or changes the verified-experience registry. Use the post-sync local skill registry for reuse, not as a progress metric.

The GPU broker admits one concurrent finite phase per configured development seat, never two for the same lane. An unresolved physical outcome retains its seat pending verified idle recovery; other seats may continue. Set development seats according to available VRAM. GPU status lists all active leases under `active`; `current` is only for legacy single-seat consumers.

The scene supervisor shares full product revisions, including planner and action skills. Paused tasks retain their exact reason and evidence, release their seat, and are never automatically retried. See the [Stage 3 lifecycle](../../roboeden/stages/skill_learning/practice/README.md).

The supervisor owns immutable corrected Reconstruction bundles under `reconstruction/versions/<revision>/agent_bundle` in the scene campaign. Original deliveries are never edited. It broadcasts model edits, gates new GPU phases until each branch judges impact, permits safe host shutdown, and journals publication/adoption separately from skill publication. Use the [Lead protocol](../../roboeden/stages/skill_learning/practice/protocol.md#correcting-a-reconstruction). To audit at five-minute intervals use `python -m roboeden.stages.skill_learning.supervisor serve "$SUPERVISOR" --review-seconds 300`.

The read-only HTTP listener is a separate process (`dashboard.json`, `dashboard.log`). Pausing or restarting the guardian does not stop the listener. Reload the same URL to see the pause banner and the last published task evidence. To serve artifacts alone use `python -m roboeden.stages.skill_learning.supervisor dashboard ROOT --bind HOST --port PORT`; this never launches the worker.

An interrupted recorded-input `agent_generated.video_validation ... plan` may release only its own GPU lease. The broker recognizes the finite command, snapshots the original host and idle controller logs before grant, and checks the new plan result for exactly zero submissions, unchanged controller records, idle controller locks and no live process from that lease. The journal event is `offline_idle_recovered`, not an action success. A missing or ambiguous proof, live replay, or physical controller attempt remains quarantined.

To drain without new reservations, atomically write `drain.json` in the supervisor root with `{"jobs":{"existing_job_id":"assigned_task_name"}}` for each target. The worker continues receiving evidence; L5 completion or rejection is not acceptance. After all specified assignments are accepted **and** have published products, it writes the pause marker; the HTTP listener remains online. A failed target leaves the drain open for review. Archive both the drain and pause markers before an explicitly authorized resume.


## Stage 3 interruption and continuation

The five-minute stall threshold applies to the whole supervised task: initial launch, L1–L4 action development, independent L5, submission, review and publication. The watchdog writes a phase-specific notification to `recovery-alerts.json`; it does not restart a developer or drive the robot. The supervisor checks the assignment, budgets, operator pause, model dependency, relay identity, outstanding GPU commands and controller receipts before deciding. A slow in-flight command is not an idle seat. The current assignment, action, evidence and previous product are retained; a blocked, incomplete or unverifiable physical outcome remains quarantined for investigation.

A trusted startup claim is written before the relay execs. A confirmed stall at an idle boundary drains just that lane and resumes the same trusted thread and isolated Lead in the original directory. Launch intent and owner receipts protect against duplicate continuation after a scheduler crash. Repeated stalls without new evidence escalate rather than endlessly restarting. Recovery does not bypass a task pause or publish a product. Lead and action attribution stay separate from these lifecycle events.

Each new campaign freezes the repository's shared libraries (including the effective package configuration) in a supervisor-owned `runtime-pin/`. Every seat and resume uses this verified read-only snapshot. Dependencies external to that tree, such as installed environments, retain their existing deployment policies.

The GPU broker registers each independent replay under `gpu/replays/` before granting execution and closes its lifecycle even when the client disappears. A host interruption is a distinct outcome with its own reason, not a synthetic planner `result.json` or a submission defect. Signal receipts distinguish timeouts from signals and identify the sender when exposed by the kernel. Reconciliation checks the actual calls and terminal controller receipts without granting acceptance. Missing, nonterminal or contradictory evidence never authorizes motion replay. See [the motivating failure cases](stage3-framework-issues.md).

An unexpected relay exit or blocked lease is reported at the next inspection. Recovery becomes eligible after five minutes without work. If the GPU broker itself is lost, its replacement keeps outstanding tickets quarantined individually on the same endpoint; other available seats are not reset. A recovery notice or released lease is never an L5 verdict.


### Budgets and same-seat recovery

Development budgets are token-only (100 M per action, 1,000 M per task by default).
A legacy snapshot's action clock is ignored; existing pause decisions are not undone.
Finite GPU leases, watchdog intervals and physical quarantine are independent controls.

A dead relay with a terminal provider quota error keeps its assignment. The supervisor
records the dependency and probes the same seat after 5 minutes, doubling to at most
60 minutes on consecutive quota failures. Other seats remain independent. Starting a
relay is not evidence of a working Lead: wait for its incident acknowledgment or new
acknowledged work. The continuation lists original receipt, trial and handoff candidates
for the open action; the Lead verifies the effect before reporting completion.
The Lead can request a safe restart with evidence without operator intervention.

For the recovery guarantees, boundaries and fault-injection tests, see [Development recovery](development-recovery.md).
