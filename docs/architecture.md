# RoboEden architecture

The [project website](https://www.ropl.ai/RoboEden/) introduces four stages.
The [paper](https://arxiv.org/html/2612.08837v1) groups the first two in
Section III-A. The CLI splits offline learning into five resumable phases.
[Studio](../roboeden/cli/studio.py) and the [CLI](../roboeden/__main__.py) share
the [scene IDs and phase labels](../roboeden/cli/core.py).

| Method | Paper | Entry point | Output |
|---|---|---|---|
| [01 · Observe & Replicate](../roboeden/stages/scene_replication/README.md) | III-A.1 | `learn --phase capture`, then `reconstruct` | A recording and an interactive digital replica |
| [02 · Task Imagination](../roboeden/stages/task_imagination/README.md) | III-A.2–3 | `learn --phase tasks`, then `graph` | Proposed tasks, a minimized multi-task graph and verified routes |
| [03 · Skill Learning](../roboeden/stages/skill_learning/README.md) | III-B, Fig. 2 | `learn --phase develop` | A versioned skill library, experience and online task planner |
| [04 · Deployment](../roboeden/stages/deployment/README.md) | III-C | `plan` | Actions, public observations and execution receipts |

## Repository layout

The research stages live in [roboeden/stages](../roboeden/stages/).
The [CLI](../roboeden/cli/) and [Studio](../roboeden/studio/) use the same coordinators.
[Services](../roboeden/services/) provide isolated launchers and MCP servers.
[Simulation](../roboeden/simulation/) and [evaluation](../roboeden/evaluation/) run on the trusted host.

[Runtime libraries](../runtime/libraries/) use [robot resources](../runtime/resources/robots/)
and [third-party sources](../runtime/third_party/). [Packs](../runtime/packs/) contain learned products.
Module tests stay with their implementation. [Cross-module checks](../roboeden/tools/validation/)
and [installation tools](../roboeden/tools/installation/) share the [release procedure](release-validation.md).

## Run offline learning in phases

After [installing the offline learning profile](installation.md#2-install-the-software), run each phase in order with one fresh ID.
Wait for each handoff to pass before starting the next phase. The
[full command](../README.md#offline-learning-pipeline) runs the same sequence.

```bash
roboeden learn --scene cd001 --id cabinet-staged --phase capture
roboeden learn --scene cd001 --id cabinet-staged --phase reconstruct
roboeden learn --scene cd001 --id cabinet-staged --phase tasks
roboeden learn --scene cd001 --id cabinet-staged --phase graph
roboeden learn --scene cd001 --id cabinet-staged --phase develop --seats 1
```

| Stage | Phase Flag | Verified Handoff |
| :--- | :---: | :--- |
| **01 · Scene observation** | `capture` | Synchronized RGB-D recording, segments, and observation video |
| **01 · Scene reconstruction** | `reconstruct` | Robot-base scene, asset catalog, model parameters, and calibration-bound config |
| **02 · Task imagination** | `tasks` | Scene-grounded language instructions |
| **02 · Multi-task graph and minimization** | `graph` | Validated full graph, certified directed Steiner tree, goal witnesses, and routes |
| **03 · Skill learning and verification** | `develop` | Parallel skill development, full-task verification, and exported Skill & Experience Pack |

After `develop`, [deploy the pack](../roboeden/stages/deployment/README.md#deploy-a-local-pack)
using the same ID (`cabinet-staged` in this example).

## How practice changes the graph

The [offline coordinator](../roboeden/cli/learn.py) verifies each handoff before
starting the next phase. The [graph solver](../roboeden/stages/task_imagination/task_graph/minimization.py)
minimizes unit-cost directed edges while retaining a path to every goal. Its
witnesses include logical implications, which require no physical action.
The [route projection](../roboeden/stages/task_imagination/task_graph/routes.py) maps
graph revisions to development work.

Scheduling spans stages 02 and 03. Equation (1) describes reuse, complexity
and diversity in terms of actions and categories. The
[implemented scheduler](../roboeden/stages/task_imagination/scheduling/batch_selection.py)
scores feasible batches using demand from remaining tasks, the cost of
unshared actions and overlap with other proposed and active work. It keeps a
Pareto frontier. The [supervisor](../roboeden/stages/skill_learning/supervisor/planning.py)
chooses work from this frontier with a model and respects active reservations.
These operational scores can rank batches differently from the raw counts
in Eq. (1). Record the code revision and scheduling inputs for comparisons.

During practice the team can revise a subtask or add an observation. The
[revision logic](../roboeden/stages/skill_learning/supervisor/revision.py) checks the
edited graph before further assignments. For the analysis in Fig. 6, distinguish
graph revisions from the number of executed actions.

## Who owns the code

| Owner | Scope |
|---|---|
| [Shared libraries](../runtime/libraries/README.md) | Robot interfaces, motion planning, perception, grasping, inference and host runtime |
| [Learning team](../roboeden/stages/skill_learning/agents/README.md) | Skill policies, planning prompts and experience in an isolated copy of the [seed](../roboeden/stages/skill_learning/seed/README.md) |
| [Pack publisher](../roboeden/stages/skill_learning/practice/products.py) | Validate revisions and publish tested products with [pack metadata](../runtime/packs/README.md) |
| [Evaluation](../roboeden/evaluation/README.md) | Review task outcomes, timing and evidence with a specified protocol |

Optimize common algorithms in the shared libraries. A scene-specific policy
can evolve independently of the supplied examples. Never edit a released pack
in place to change its behavior. Export and test a new revision instead.

## Trust and persistence

Only a trusted host opens an [original simulation](../roboeden/simulation/README.md).
Capture receives a scoped public bridge. Reconstruction receives the selected
recording. Task imagination and practice consume the verified reconstruction
and public observations. Planners receive only public inputs and selected tools.
The simulator state and evaluator cameras stay on the host.

The [launcher](../roboeden/services/functions/launch_stage.py) uses
[explicit profiles](../roboeden/services/functions/manage_mcps.py). Historical run names
are persistent identifiers. They need not match the source directory names.
Use a fresh ID for each episode and the same ID across phases of one learning run.

| Directory under `runs/` | Contents |
|---|---|
| `capture/<id>/recording/` | Public recording delivery |
| `reconstruction/<id>/agent_bundle/` | Calibrated replica for the next phase |
| `task_design/<id>-*/` | Task proposal, graph, campaign and supervisor state |
| `task_development/<lane>/agent_generated/` | Writable copy for one development lane |
| `studio/<id>/` | Status, handoff checksums and exported pack for a learning run |
| `evaluation/<id>/` | Deployment evidence and reports |

Provider settings are pinned per job. Isolated API workers use a temporary
local relay. Keep credentials, logs, models and generated evidence outside
the distributed files. See [installation](installation.md) and
[validation](release-validation.md).
