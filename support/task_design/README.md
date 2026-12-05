# Task design and Stage 3 handoff

The top-level module commands are stable launch interfaces. For implementation, start in
one of the packages below. Prompt text lives in the separate [support prompt library](../prompts/README.md).

### Sequence from accepted Imagine tasks

Run `python -m support.task_design.run_sequence --scene ts001` from the repository root.
The default source is the pinned Imagine baseline; no Imagine call is made.
Use `--task TASK_ID` only for a labeled subset smoke run. Each run gets its own directory.
`--replay RUN` rebuilds in a fresh directory from verified identical request evidence,
without inference. Open `report.html` for the graph and `state_graphs.json` for its data.

Sequence submits its whole draft to [check_sequence](../mcps/sequence_check/server.py).
Only the host-bound scene IDs are allowed (including scoped joints; no invented receptacles).
The [contract compiler](design/sequence_contract.py) checks grounded literals, one-gripper occupancy,
shared initial facts and dependencies, then emits stable object symbols and propagated states.
The final assistant message is a receipt, not a second copy of the scene.
`joint_generation/SCENE/response.json` holds the compiled result under `result`;
the timestamped public journal and check receipts retain drafts and correction attempts.
All paths start independently in the same initial state; equivalence groups never delete tasks.
Validation and graph generation are symbolic, not an execution or goal-success test.

| Package | Responsibility | Starting points |
|---|---|---|
| [design](design/) | Orchestrate imagination, optional clarification, joint sequence generation and deterministic validation; assemble or revise whole-scene designs. | [generate.py](design/generate.py), [requests.py](design/requests.py), [validation.py](design/validation.py) |
| [graph](graph/) | Parse grounded predicates, propagate effects, verify paths, build region graphs and analyze coverage. Does not call models or start services. | [predicates.py](graph/predicates.py), [verify_paths.py](graph/verify_paths.py), [build.py](graph/build.py) |
| [supervisor](supervisor/) | Own one scene; rank and dispatch natural-language tasks, apply local revisions, supervise named actions and monitor liveness. | [Operator guide](../docs/campaign-supervisor.md), [service.py](supervisor/service.py), [events.py](supervisor/events.py), [watchdog.py](supervisor/watchdog.py) |
| [campaign](campaign/) | Initialize/version a board, choose compatible work, reserve seats, prepare contracts and resume routes. | [start.py](campaign/start.py), [queue.py](campaign/queue.py), [assignment.py](campaign/assignment.py), [continuation.py](campaign/continuation.py) |
| [feedback](feedback/) | Inspect attempts and skill diaries, monitor progress, manage human replies, propose revisions and check end-to-end acceptance. | [watch.py](feedback/watch.py), [progress.py](feedback/progress.py), [feasibility.py](feedback/feasibility.py), [redesign.py](feedback/redesign.py), [acceptance.py](feedback/acceptance.py) |
| [reporting](reporting/) | Design reports, dashboard, usage metrics and human feedback UI. Submits decisions through the feedback layer. | [design_index.py](reporting/design_index.py), [graphs.py](reporting/graphs.py), [dashboard.py](reporting/dashboard.py), [templates](reporting/templates/) |
| [infra](infra/) | Request transport/cache, stable JSON serialization and hashes. No task-selection policy. | [model_request.py](infra/model_request.py), [artifacts.py](infra/artifacts.py) |
| [stage3_runtime](stage3_runtime/) | GPU lease broker and copyable commands used inside Stage 3. | [gpu_lease.py](stage3_runtime/gpu_lease.py), [stage_phase.py](stage3_runtime/stage_phase.py) |

The [edge evidence interface](stage3_edge_io.py) stays at its public path: the dispatcher
copies it and its [experience helper](../functions/edge_experience.py) into the isolated
run. It must work there without the host-side prompt library.

## Model and reasoning settings

The host loads [task-design-models.toml](../config/task-design-models.toml) at startup.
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

- **Design directory:** [reconstruction-derived packet](../docs/imagination-input.md) in `observations/<scene>/`, `tasks.json`, `decompositions.json`, `validation.json`,
  `state_graphs.json`, rendered model requests and their results.
- **Campaign board:** pinned graph version, candidate routes, assignments, immutable
  revisions, registry, feedback, and dashboard. The board is not the product tree.
- **Supervised Stage 3:** [single-task Lead and private product copy](../stage3/README.md); no operator contracts are sent.
- **Legacy edge campaign only:** rendered `startup.md`, `edge-plan.json`, `route-witness.json` and
  `contracts/E<number>.json` go in; receipts, observed images, checkpoints and independent
  replay evidence come back. Editing a host template does not rewrite an issued work order.

Use the documented `python -m support.task_design.run_roboeden_task_design` and
`python -m support.task_design.start_campaign` interfaces as before. For new Python imports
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
