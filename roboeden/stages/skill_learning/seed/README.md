# Robot Skills and Task Planning

This checked-in directory is the product seed, not a campaign worktree. Provides perception geometry, single actions, a simulation host, and a continuous task planner. Each skill performs one action; the planner selects the next action and assesses task outcomes from images.

| Directory | Python package | Responsibility |
|---|---|---|
| [action_tools](action_tools/README.md) | `roboeden_action_tools` | Perception geometry, candidate and path computation, held-object memory |
| [library_mcp](library_mcp/README.md) | `action_skills` | MCP interfaces and unified feedback for `view_localized_target`, `grasp_with_vertical_lift`, and `place_on_horizontal_surface` |
| [runtime](../../../../runtime/libraries/runtime/README.md) | `roboeden_runtime` | Scene hosting, observation cache, whole-trajectory execution, communication, isolation, and logging |
| [video_validation](video_validation/README.md) | — | Source-video frame selection, synchronized robot/RGB-D inputs and isolated planning-only checks |
| [task_planner](task_planner/README.md) | `agent_generated.task_planner.run` | Image-based decisions and action calls in a single model session |
| [examples/grasp_and_place](examples/grasp_and_place/README.md) | — | Short clients calling the installed MCP |

Skills reuse foundational algorithms from [libraries](../../../../runtime/libraries/README.md). Resource paths are configured in [config.toml](config.toml); skill-specific parameters are in the [skill configuration](library_mcp/src/action_skills/config.toml).

## Installation

From the repository root, in a Python 3.11 environment with RoboEden's foundational packages and dependencies installed:

```bash
python -m pip install --no-deps --no-build-isolation \
  -e runtime/libraries/runtime \
  -e roboeden/stages/skill_learning/seed/action_tools \
  -e roboeden/stages/skill_learning/seed/library_mcp
```

This installs the runtime and seed packages in editable mode for standalone checks. Do not reinstall campaign snapshots into a shared Python environment. Linux isolation uses `bwrap`; see [host usage](../../../../runtime/libraries/runtime/README.md) for resource preparation and startup. The task planner uses the local `codex app-server`.

## Running

Use the [Stage 3 launcher](../../../../README.md#learn-from-a-scene) to initialize `runs/task_development/<id>/agent_generated/`. Edit only that copy. The [runtime host guide](../../../../runtime/libraries/runtime/README.md#starting-the-host) shows how to bind the selected bundle and start the host using the run-local application. Use the [planner launcher](task_planner/README.md#running) after readiness. For original-scene testing, [Stage 4](../../../evaluation/README.md) requires an explicit product source and runs from a separate evaluation copy.

Use new outputs for host attempts and task records. Connect only one skill client to each host.

## Usage and Development

- Calling skills: [Codex integration](library_mcp/README.md#calling-through-codex) and [skill API](library_mcp/docs/api.md).
- Implementation: [code structure](DEVELOPMENT.md) and [skill call chain](library_mcp/docs/development.md).
- Keep product tests with the run-local source; store logs, recordings and reports elsewhere in the same run. Do not edit this seed during a campaign.

## Robot selection

Use the project [robot selector](../../../../docs/robot-selection.md). Maintained stage templates reference it instead of repeating robot identity or resource roots. Generated deliveries pin their own robot-profile snapshot; existing evidence is not rewritten when the project selection changes.

## Box-only perception

All target actions require a nonempty `target_hints` list; placement requires `destination_hints`. Labels alone do not localize objects. Hosting provides grasp inference and gripper geometry. When the protected automatic return is attempted, the planner receives robot camera views from both before and after it; otherwise it receives only final views.
