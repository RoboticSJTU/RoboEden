# 02 · Task Imagination

Use `roboeden learn --phase tasks` for proposals and `--phase graph` for
symbolic routes and minimization. The scheduler runs during `--phase develop`
so practice feedback can change the next batch. See [the pipeline](../../../README.md#offline-learning-pipeline).

## From proposals to a practice batch

1. [Compile task sequences](proposal/sequence_contract.py) against the observed inventory.
2. [Construct the graph](task_graph/build.py) and [verify paths](task_graph/verify_paths.py).
   Preserve implication edges separately from physical actions.
3. [Minimize the graph](task_graph/minimization.py) and retain a witness for each goal.
   [Path cover](task_graph/path_cover.py) solves a separate coverage problem.
4. [Select compatible batches](scheduling/batch_selection.py) from the pending tasks.
   The [supervisor](../skill_learning/supervisor/planning.py) requests a model decision
   among nondominated options and reserves the selected work.

The implementation uses downstream demand, residual cost and category overlap.
These account for shared skills and active reservations. See the [paper mapping](../../../docs/architecture.md)
for the relationship to Eq. (1).

The top-level module commands are stable launch interfaces. For implementation, start in
one of the packages below. Prompt text lives in the separate [support prompt library](../../services/prompts/README.md).

### Sequence from accepted Imagine tasks

For a local Imagine export, run `python -m roboeden.stages.task_imagination.run_sequence --scene ts001 --baseline PATH` from the repository root. Supply the baseline directory with its catalog, source and checksums. This command does not call Imagine.
Use `--task TASK_ID` only for a labeled subset smoke run. Each run gets its own directory.
`--replay RUN` rebuilds in a fresh directory from verified identical request evidence,
without inference. Open `report.html` for the graph and `state_graphs.json` for its data.

Sequence submits its whole draft to [check_sequence](../../services/mcps/sequence_check/server.py).
Only the host-bound scene IDs are allowed (including scoped joints; no invented receptacles).
The [contract compiler](proposal/sequence_contract.py) checks grounded literals, one-gripper occupancy,
shared initial facts and dependencies, then emits stable object symbols and propagated states.
The final assistant message is a receipt, not a second copy of the scene.
`joint_generation/SCENE/response.json` holds the compiled result under `result`;
the timestamped public journal and check receipts retain drafts and correction attempts.
All paths start independently in the same initial state; equivalence groups never delete tasks.
Validation and graph generation are symbolic, not an execution or goal-success test.

| Package | Responsibility | Starting points |
|---|---|---|
| [proposal](proposal/) | Orchestrate imagination, optional clarification, joint sequence generation and deterministic validation; assemble or revise whole-scene designs. | [generate.py](proposal/generate.py), [requests.py](proposal/requests.py), [validation.py](proposal/validation.py) |
| [task_graph](task_graph/) | Parse grounded predicates, propagate effects, verify paths, build region graphs and analyze coverage. Does not call models or start services. | [predicates.py](task_graph/predicates.py), [verify_paths.py](task_graph/verify_paths.py), [build.py](task_graph/build.py) |
| [supervisor](../skill_learning/supervisor/) | Own one scene; rank and dispatch natural-language tasks, apply local revisions, supervise named actions and monitor liveness. | [Operator guide](../../../docs/development/campaign-supervisor.md), [service.py](../skill_learning/supervisor/service.py), [events.py](../skill_learning/supervisor/events.py), [watchdog.py](../skill_learning/supervisor/watchdog.py) |
| [campaign](../skill_learning/campaign/) | Initialize/version a board, choose compatible work, reserve seats, prepare contracts and resume routes. | [start.py](../skill_learning/campaign/start.py), [queue.py](../skill_learning/campaign/queue.py), [assignment.py](../skill_learning/campaign/assignment.py), [continuation.py](../skill_learning/campaign/continuation.py) |
| [feedback](../skill_learning/feedback/) | Inspect attempts and skill diaries, monitor progress, manage human replies, propose revisions and check end-to-end acceptance. | [watch.py](../skill_learning/feedback/watch.py), [progress.py](../skill_learning/feedback/progress.py), [feasibility.py](../skill_learning/feedback/feasibility.py), [redesign.py](../skill_learning/feedback/redesign.py), [acceptance.py](../skill_learning/feedback/acceptance.py) |
| [reporting](reporting/) | Design reports, dashboard, usage metrics and human feedback UI. Submits decisions through the feedback layer. | [design_index.py](reporting/design_index.py), [graphs.py](reporting/graphs.py), [dashboard.py](reporting/dashboard.py), [templates](reporting/templates/) |
| [infra](infra/) | Request transport/cache, stable JSON serialization and hashes. No task-selection policy. | [model_request.py](infra/model_request.py), [artifacts.py](infra/artifacts.py) |
| [execution](../skill_learning/execution/) | GPU lease broker and copyable commands used inside Stage 3. | [gpu_lease.py](../skill_learning/execution/gpu_lease.py), [stage_phase.py](../skill_learning/execution/stage_phase.py) |

The dispatcher copies the [edge evidence interface](../skill_learning/edge_io.py)
and its [experience helper](../../services/functions/edge_experience.py) into the isolated
run. It must work there without the host-side prompt library.

## Model and reasoning settings

The host loads [task-design-models.toml](../../services/config/task-design-models.toml) at startup.
Both fields resolve independently: **CLI override > role setting > shared defaults**.
Edit `roles.imagination` for language instructions and their object references.
Other roles cover clarification, sequence generation, campaign reviewers and the trusted
campaign root. This policy does not change the isolated Stage 3 team or product planner.

- Omit both flags to use the file. Pass `--reasoning-effort high` to change only effort,
  `--model MODEL` to change only model, or `--model-config FILE` for a separate policy.
- `codex:MODEL` uses the local Codex login; bare `MODEL` uses the SDK and its existing
  environment/YAML credentials. Do not place credentials in this TOML.
- The effort `default` omits the provider effort argument. Restart long-running
  watchers to pick up edits; a watcher started without an image remains observation-only.
- The design manifest records the settings by role and each response records its model
  and effort. Use a fresh output if settings change. Offline revalidation does not
  consult the current TOML for historical runs.

## On-disk boundaries

- **Design directory:** [reconstruction-derived packet](../../../docs/development/imagination-input.md) in `observations/<scene>/`, `tasks.json`, `decompositions.json`, `validation.json`,
  `state_graphs.json`, rendered model requests and their results.
- **Campaign board:** pinned graph version, candidate routes, assignments, immutable
  revisions, registry, feedback, and dashboard. The board is not the product tree.
- **Supervised Stage 3:** [single-task Lead and private product copy](../skill_learning/practice/README.md); no operator contracts are sent.
- **Legacy edge campaign only:** rendered `startup.md`, `edge-plan.json`, `route-witness.json` and
  `contracts/E<number>.json` go in; receipts, observed images, checkpoints and independent
  replay evidence come back. Editing a host template does not rewrite an issued work order.

Use the documented `python -m roboeden.stages.task_imagination.run_roboeden_task_design` and
`python -m roboeden.stages.skill_learning.start_campaign` interfaces as before. For new Python imports
use the implementation packages above, not CLI modules or the legacy prompt-builder aliases.

### Initially satisfied goals

The review graph, raw model response, and top-level task catalog are experimental
evidence: they still include zero-action paths. Use `handoff/tasks.json` and
`handoff/decompositions.json` for downstream work; `handoff/initially_satisfied.json`
lists the excluded task names and their verified witness path IDs by scene.
One verified, complete zero-action path of a feasible task suffices to exclude
the whole task, including alternate nonempty paths. No paths, failed checks
or an incomplete prefix are not evidence of an initially satisfied goal.
Campaign initialization applies the same rule to its working catalog and to
both generated and supplied route witnesses, including for older sealed designs.
The board keeps the unmodified graph and model receipts as reference evidence.
