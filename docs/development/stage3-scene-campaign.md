# Start a Stage 3 scene campaign and give feedback from its dashboard

For code ownership and prompt editing, see the [runtime boundaries](../architecture.md) and
[prompt library](../../roboeden/services/prompts/README.md).

Use a dedicated campaign directory for one reconstructed scene. The campaign
starts with an empty experience registry unless an existing registry is
explicitly imported. Every developer reads the full registry for this campaign
before an edge trial. Development can use one to three seats, with simulator
and local inference phases serialized by the shared GPU broker.

## Prepare the inputs

From the repository root, identify the reconstructed Stage 3 delivery and the
matching runtime robot configuration. Use the runtime environment and full
Codex CLI installation described in the [Stage 3 handoff](../../README.md#learn-from-a-scene).
The selected Codex installation must include its matching helper executables
and have a working host login. Set `ROBOEDEN_ENV` to the Stage 3 environment
directory if it is outside the standard deployment. The dashboard uses Pillow
to check uploaded images.

The design command prepares the named views and reduced scene summaries directly from
the delivery. See the [Imagine input contract](imagination-input.md).

If the scene has no approved task design yet, generate it and inspect the
graph report.

```bash
SCENE=ws001
DESIGN=runs/operator_design/ws001
DELIVERY=runs/reconstruction/ws001
BOARD=runs/task_design/ws001-development

python -m roboeden.stages.task_imagination.run_roboeden_task_design \
  --input "$DELIVERY/agent_bundle" --agent-config "$DELIVERY/agent_config.toml" \
  --scene "$SCENE" --output "$DESIGN" \
  --prompt-mode simulator --planning-mode development
```

For an initial batch of scene feasibility questions, use
`--clarify-imagination` on the design command and repeat it with
`--imagination-answers FILE` after collecting the answers. Those decisions belong
to task design. The live feedback section below handles evidence produced
during Stage 3 development.

## Initialize and start

For approved Sequence runs, the default start now uses the [single-scene supervisor](campaign-supervisor.md). The commands and service lifecycle below describe the explicitly selected legacy edge-contract mode.

```bash
python -m roboeden.stages.skill_learning.start_campaign init "$BOARD" \
  --scene "$SCENE" --design "$DESIGN" \
  --bundle "$DELIVERY/agent_bundle" --agent-config "$DELIVERY/agent_config.toml" \
  --seats 3

python -m roboeden.stages.skill_learning.start_campaign start "$BOARD" --legacy-edge-campaign \
  --bind 127.0.0.1 --port 8082
```

`init` pins the graph and checks the scene package against its design hash when
available. It verifies the selected route witnesses and reserves distinct GPU
seat credentials. Follow this with `start`, which launches the broker, dashboard,
feedback watcher, and dispatcher as persistent local processes. It prints the
dashboard URL after checking readiness. Stage 3 agents launch through
`roboeden/services/functions/desktop_start.py`; the product planner remains a run-local
tool used by the developer.

The dispatcher picks compatible development routes from the heuristic order
and uses available model feedback for reordering. If the design directory
already contains `pruning-filtered.json` or `action-classes.json`, the initializer
uses those files. Pass `--pruning FILE` or `--action-classes FILE` to select
different approved inputs. With no supplied pruning, the initializer selects
the shortest verified complete original route for each task. With no
classification file, the exact graph groups provide the fallback action
classes. A classification file is a JSON array of records containing
`edge_id`, `category`, and `detail` for every raw graph edge.

Optional flags:

- `init --order FILE` supplies first-round choices. The file contains a
  `choices` array with `task`, `reason`, and `first_step_check` for each disjoint
  task route. The Chinese `reason_zh` and `first_step_check_zh` fields are
  accepted too.
- `init --experience-registry DIRECTORY` imports a reviewed registry
  explicitly. Use a new board for a new cold start.
- `start --codex PATH` selects a complete host Codex installation for both the
  trusted root and its isolated child. The host-side [model policy](../../roboeden/services/config/task-design-models.toml)
  is loaded unless overridden. Use `--developer-model` or `--developer-reasoning-effort`
  to override the trusted root separately from the reviewers.
- `start --model-request MODULE:CALLABLE` uses an existing model transport. It receives
  the resolved model as before and `reasoning_effort` as a keyword argument.
  Legacy six-argument callbacks require effort `default`. API credentials for a bare
  model still come from the existing environment or credential YAML.


Check available GPU memory before selecting multiple seats. The lease broker
serializes execution across the campaign, and resident simulators still use
memory. For feedback from another machine, set `--bind` to the actual host
address on the trusted LAN and open the printed URL. Use the same address
and port for submissions.

## Give feedback while development continues

Open the live dashboard and select the human feedback panel. An open request shows the task,
the specific question, and links to its archived evidence. Choose the development hint option
and submit text or a photo. PNG, JPEG, and WebP photos up to 5 MiB can be
attached. If the original task is infeasible, choose the option to confirm infeasibility,
explain why, and submit the stop decision.

Feedback is saved in the campaign’s `human-hints/` directory. The watcher
prioritizes replies for review. Text and any attached photo are included in
the next affected feasibility review and task redesign. The blocked work
continues once it has a supported plan. Other eligible work keeps running
while the human or reviewer is considering the request. An infeasibility
decision stops future dispatch for that task and preserves its accumulated
evidence and experience. An active developer sees the decision at its next
safe boundary.

The dashboard shows verified edge counts for the selected route. A completed
task uses the route that actually passed the independent C0 replay. The
dashboard also shows the two token charts and archived half-hour snapshots.
Use the live page for submissions.

## Inspect and resume services

The campaign directory contains `service-logs/`, `dispatch-status.json`,
`progress-review.json`, and `gpu/status.json`. Use `progress-review.json`
to distinguish newly verified progress, working diagnostics, and waiting.
Keep the board and generated records under `runs/`.

- Repeating the same `start` command adopts the already-running local services
  and starts missing services. Inspect their individual logs if startup fails.
- Create `pause-continuous-dispatch.request` in the board to pause new
  assignments. In-flight agents finish their current work under the broker.
  Create `pause-feedback.request` separately to pause background reviews.
  Remove the corresponding request when ready to restart the service.
- A GPU lease with an unresolved execution outcome requires the recorded
  controller evidence and idle verification before recovery. See the
  [continuous dispatch guide](edge-development-experience.md#run-continuous-stage-3-dispatch)
  for broker and controller checks.

For scripted feedback to an existing request, the same board supports
`python -m roboeden.stages.task_imagination.task_feasibility BOARD REQUEST --hint TEXT`
or `--infeasible REASON`.
