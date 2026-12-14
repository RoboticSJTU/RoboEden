# Transfer development experience between operators

Register one experience case for one graph edge and execution version. Include
the source and target nodes, capability, mechanism, relevant physical
constraints, observed attempts, and evidence for each attempt. Preserve failures
with their applicability limits. Put distilled lessons in `transfer_notes`.
Give each lesson a concrete condition it applies to and an observation that
could disconfirm it. A whole-task benchmark may supply a bound action receipt
for a particular edge.

For a similarity-filtering experiment, retrieve a small number of cases for
the current edge through `roboeden.services.functions.edge_experience.experience_context`. Similarity
starts at the skill, mechanism and physical constraints. Choose a useful prior
early. Recompute target frames, visibility, contacts and safe motion from the
current observations. Continue normal independently bound acceptance.

Use `operation_scope` to require meaningful fixture equivalence when
retrieving a case. For CD001 drawer closure, query `upper-drawer` for
the upper tray and `lower-drawer` for the lower tray. The selected case must
have the same scope before physical similarity ranking is applied.

For an operator-scoped development caller, wrap its diagnostic callback with
`with_edge_experience(diagnose, registry, edge, mode=...)` before passing it to
`run_development`. Modes `none`, `raw`, and `distilled` support comparisons.
Record case IDs that informed the first attempt and the observation used to
adapt them. Use the same source snapshot, runtime, stop state, and independent
acceptance for matched comparisons. Report GPU queue time separately.

Record case evidence in an immutable run directory or a packaged registry with
content hashes. Keep raw outcome evidence and operator-specific technical
notes readable independently of the whole task that supplied them.

## Stage 3 campaign feedback

Record one immutable attempt per operated edge. In an active campaign, mirror the
shared registry into each task run with `mirror_cases`. On the local campaign filesystem,
new or recently modified evidence is hashed on every check. A digest first obtained in
the two-second ctime settling window is never cached; settled, unchanged files can
reuse a verified digest. This applies to both the source and the run-local mirror.
Before every attempt run
`python -m roboeden.stages.skill_learning.edge_io prepare RUN E123`. The resulting
packet contains the entire published registry, with raw evidence references and
transfer notes. Matching relationships determine display order without limiting
the list. Use the packet's relative evidence paths inside the run. The independent
full-task evaluation still receives the task and its normal observations.

The worker writes `edge-attempts/*.json`. Required fields are `edge_id`,
`attempt_id`, `context`, `status`, `evidence`, and `observed_outcome`. Record
the original `action_receipt` whenever the controller handled the attempt. If a
source or planning check stopped the attempt before any action receipt, record
`source_assessment` instead, with its actual RGB files in `evidence`.
Acceptance requires an `acceptance` file whose independent
actual-image verdict and observation match the original physical receipt. Supply
`transfer_notes` and `skill` when applicable. For a newly developed capability
add `new_capability` with `skill_id`, its run-local `implementation`,
`capability_version` (the implementation SHA-256), and optional `applies_to`
edge IDs grounded in the original action class. Include the `skill-diary/`
entry in the attempt evidence. The registry stores the validated implementation
alongside the diary so other lanes can inspect the exact version. Applicability
identifies where to try reusing the skill, with independent acceptance still
required on each edge.

Call `review_skill_applicability` with the accepted diary and a reviewer.
It passes the implementation identity, evidence-linked diary and original
same-class action descriptions to the reviewer and records its decision in
`skill-reclassifications/<capability_version>-<edge_id>.json`. The review binds
the archived implementation version and source edge and supplies `applies_to`
candidate IDs from the same original action class. The review does not edit the
original attempt or grant acceptance to other edges.

The trusted campaign caller runs `observe_campaign` in
`roboeden.stages.skill_learning.feedback.observe`. It checks and publishes new attempts,
synchronizes the worker registries, and records which pending edge classes and
ranks changed. Supply a version-pinned specification callback from
`create_revision_callback` when the caller can regenerate the full design.
Failures produce `failure-review/*.json` with the preceding route and incoming
edges. A worker writes the corresponding schema-checked `*.decision.json`
before retry; the coordinator records the diagnosis and any graph proposal.
A graph revision still requires new physical checks before promotion. Replan
requests are retained independently from the current ranking. The scheduler
uses them at the next safe assignment boundary. To use the model-assisted
strategy, call `select_pending_tasks` with the latest ranking and the model
chooser. It passes the new scores and classes to the chooser, checks that the
proposed pending tasks do not share undeveloped edges, and records the choices
without modifying active assignments.

## Run continuous Stage 3 dispatch

For a new scene, use the [campaign startup and live feedback guide](stage3-scene-campaign.md)
to prepare a board and start the local services. The manual procedure below
also supports boards that already have Stage 3 seats.

Use a prepared campaign board with `campaign.json`, `state_graphs.json`,
`action-classes.json`, `candidates.json`, and `assignments.json`. Keep the
pruned task witnesses for the same graph version. Register one to three Stage 3
seats that were started through `roboeden/services/functions/desktop_start.py`, with
distinct GPU broker credentials in their run directories. Keep the broker
credentials and run evidence local.

Run the feedback watcher and dispatcher in separate supervised processes from
the repository root.

```sh
python -m roboeden.stages.skill_learning.watch_campaign "$board" --model "$model" --image "$scene_image"
python -m roboeden.stages.skill_learning.continuous_dispatch "$board" --config "$dispatch_config"
```

The dispatcher reads a JSON file with this structure. Relative paths resolve
from the repository root. The slot log is the trusted root Codex JSONL output.

```json
{
  "run_prefix": "scene-campaign",
  "bundle": "runs/reconstruction/scene/agent_bundle",
  "agent_config": "runs/reconstruction/scene/agent_config.toml",
  "pruning": "runs/task_design/scene-campaign/pruning-filtered.json",
  "broker_status": "runs/task_design/scene-campaign/gpu/status.json",
  "slots": [
    {
      "task": "place_toy",
      "run": "runs/task_development/scene-campaign-s1",
      "log": "runs/task_design/scene-campaign/bootstrap/scene-campaign-s1.jsonl"
    }
  ]
}
```

The broker can be started with
`python -m roboeden.stages.skill_learning.execution.gpu_lease serve --tokens "$tokens" --state-dir "$gpu_dir"`.
The local tokens file maps seat aliases to private tokens. Each seat's
`gpu_lease.json` supplies its lane, token and broker port. The optional
`broker_restart_command` is a trusted argument array that restarts the same
broker on the same port with `--verified-idle`. It runs only for a recognized
pre-action failure after checking controller locks and GPU processes.
The optional `codex_command` replaces the executable and arguments for the
trusted root and must emit JSONL. Set the normal Stage 3 runtime environment
before starting dispatch. The watcher can use an existing model adapter via
`--model-request MODULE:CALLABLE`.

Watch `dispatch-status.json` for seat assignments and blocked phases. A free
seat can use a still-compatible model choice from the same graph or the
current heuristic order while feedback is pending. The successor prepares a fresh C0 in the
official Stage 3 run and receives the full archived edge experience before
each attempt. A verified edge can feed subsequent development immediately.
Whole-task completion also requires an independent C0-to-target receipt.
For a planned pause, create `pause-continuous-dispatch.request` on the board.
Existing Stage 3 runs continue. Remove the file before restarting the dispatcher.
Use `pause-feedback.request` separately to pause feedback processing.

When a seat becomes free, check the exited task for a route proposal or a
pending route review before selecting new work. Resume an untried alternate
through the original trusted and isolated threads on the same GPU seat.
This precedes the heuristic queue. Older blocked tasks with untried proposals
for the same seat can resume when the most recent task has no alternate.
Keep the original accepted prefix and terminal. Freeze alternate contracts
and store trial evidence under the run's `route-trials/` directory. Preserve
the original receipts. If a trial is blocked, log the evidence and any next
alternate for the same task. When the last alternate is exhausted and its
failure evidence is available, send the original task back for decomposition.
The model sees the scene's task decompositions, recorded development progress,
verified checkpoints, and the original terminal. Requests and decisions go to
`task-redesign/`. The graph revision preserves unaffected routes and records
the replacement suffixes and remaining validation under `design-revisions/`.
Use the latest accepted edges and skill diary when ranking ready work. Give
a feasible revised route first use of its original seat when next available.
While the watcher prepares a revision or collects feedback, try any independent
route that is ready or use the seat for another task.
Whole-task acceptance requires independent evidence from the declared start.

Each independently archived execution records whether it verified a step,
failed following physical motion, failed a source predicate, or remains
unresolved. A verified step is partial evidence and the task is confirmed
feasible after its independent C0 replay. Each new archived result is reviewed
with the relevant earlier trials, supported routes, and original evidence.
The reviewing agent chooses a further experiment, route change, redesign, or
a specific human question based on what the evidence supports. If the agent asks
for a hint, the request under `human-hints/` includes original evidence hashes.
The task can keep testing independent hypotheses while the answer arrives.
Record exactly which operations depend on unresolved feedback. A reply is
reviewed when received and included in the next affected decomposition.
A human infeasibility decision removes the task from future development and
refreshes the order. Existing skill and trial records remain in the registry.
Reply with `python -m roboeden.stages.task_imagination.task_feasibility BOARD REQUEST --hint TEXT`
or use `--infeasible REASON` to stop the task.

Development order uses action classes and verified experience. Each operator
in the inventory and path cover represents an exact action. State inclusion
can still establish a valid graph connection or show which predicates an
observation covers.

## Review actual development progress

The [development progress review](../../roboeden/stages/skill_learning/agents/protocols/experiments.md#development-progress-review)
applies to standalone tasks and campaigns in every scene. The dispatcher
writes `progress-review.json` and preserves individual checks under
`progress-reviews/`. The default cadence is ten minutes. Set `review_seconds`
in the dispatch configuration to honor a different user cadence.
The check records new controller receipts as they appear and tracks the first
archived acceptance of an edge within each task and graph version. Controller
receipts include the outcome and number of action steps. Diagnostic results
and blocked work have separate fields. A dispatch heartbeat does not count
as advancement. If an archived attempt's digest changes, the watcher records
its rejection and continues processing other attempts.

The watcher investigates open requests in `blocker-reviews/` using the real
attempt and dispatch evidence. It records a concrete next experiment and the
evidence required to verify recovery. Active runs receive the scoped request in
`development-reviews/`. The owning lead inspects the originals, tries the
repair or diagnostic, and checks its effect before closing the issue. Continue
independent ready routes while an affected dependency remains unresolved.

If a direct controller client exits after a known rejection, the lease wrapper
can verify a fresh, terminal, zero-step controller receipt under the idle
controller lock and release the GPU. This releases a resource while the
attempt remains unaccepted. An absent, stale, partial, or uncertain receipt
does not satisfy the recovery check.

A client that exits before reaching the controller can also release its lease
when the wrapper verifies the same live host and observation, no new controller
log entries, and no surviving phase client. The wrapper parks and verifies the
lane's inference worker before releasing the lease. An interrupted or timed-out
command remains subject to the controller outcome check.
