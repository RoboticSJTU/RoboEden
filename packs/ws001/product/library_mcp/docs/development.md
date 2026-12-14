# Skill Implementation and Integration

## File Responsibilities

| File | Responsibility |
|---|---|
| Each category's `tools.py` | Declare MCP parameters and bind request types, configuration types, and action functions |
| `contracts.py` | Target requests, placement requests, and image bounding-box hints |
| `settings.py` / `config.toml` | Configuration types, foundational package defaults, and skill-specific parameters |
| `controller.py` | Single-call lifecycle, on-demand perception, memory synchronization, execution, and logging |
| `manipulation/` / `active_perception/` | Grasp/place and wrist-camera motion |
| `feedback.py` | Convert internal results into status, brief explanations, and phase-labeled robot RGB |
| `server.py` | Service creation, tool registration, host connection, and serial-call lock |

## Call Chain

`server.create_server()` registers tools from both categories. Each tool calls `SkillController.run()` under the lock with explicit bindings:

| Tool | Request type | Configuration type | Action function |
|---|---|---|---|
| `grasp_with_vertical_lift` | `VerticalGraspRequest` | `VerticalLiftGraspSettings` | `manipulation.grasp_with_vertical_lift.grasp_with_vertical_lift` |
| `place_on_horizontal_surface` | `PlaceRequest` | `HorizontalSurfacePlaceSettings` | `manipulation.place_on_horizontal_surface.place_on_horizontal_surface` |
| `view_localized_target` | `TargetViewRequest` | `LocalizedTargetViewSettings` | `active_perception.view_localized_target.view_localized_target` |

`run(action, request, function, *, request_model, settings_model)` reads the cached observation, parses the request and configuration, initializes the robot, synchronizes memory, and calls `function(controller, request)`. Configuration comes from the action's namesake TOML section; configuration types supply foundational package defaults. The controller does not select request or configuration types by action name.

Robot state and held-object memory initialize independently of target extraction. The product controller uses mandatory-box RGB-D geometry, with geometry evidence recorded in action logs. The three actions acquire geometry with `acquire_target()` or `capture_views()`, plan complete paths using action_tools, and compile path segments and gripper signals with `command_trajectory()`.

`execute_trajectory(commands, phases, *, final_joints, final_eef, gripper_phase=None)` submits one trajectory and records theoretical endpoints and execution receipts. `gripper_phase` identifies the `close` or `release` phase for held-object memory bookkeeping. The shared feedback layer reads the cached final observation and writes logs at completion.

## Automatic Manipulation Return

The controller runs `automatic_return.return_to_ready` once after a manipulation function's last robot trajectory reports completion, before final feedback. This is automatic even if the task effect is uncertain; it is not an MCP choice. Unexecuted/interrupted/unknown trajectories and AP calls do not trigger it.

`src/action_skills/automatic_return.toml` stores the operator's arm target in configured `arm_joint_names` order, excluding fingers, and the planning timeout. The current target is Franka Ready: `[0, -pi/4, 0, -3*pi/4, 0, pi/2, pi/4]` radians, as used by the [official joint-motion example](https://github.com/frankarobotics/libfranka/blob/main/examples/generate_joint_position_motion.cpp). Change it explicitly when deploying a different robot; it is not an all-zero joint vector. Stage 3 agents must not alter this protected runtime/configuration or bypass the controller. New manipulation implementations belong in the manipulation category and use `execute_trajectory` for every robot motion.

Return planning uses the current RGB-D and measured arm/finger state, locks the planning fingers, and includes remembered payload geometry when held. It keeps closing force for a held estimate, otherwise preserves the observed opening. The postlude preserves the gripper command and returns execution feedback without a task-effect gate or settling wait. Joint limits and ordinary collision planning still apply; there is no unchecked straight-line fallback. Holding remains an estimate, not a guarantee against slip.

The primary trajectory and receipt remain intact. The postlude has its own `automatic_return/` log and trajectory; parent `executions` retains ordered raw receipts, while `execution` and `action_steps` aggregate both motions. The controller keeps the primary receipt observation for `before_return` and reads final cached RGB for `after_return` after the postlude. Without a postlude it returns only `final`. A blocked, interrupted, or failed return reports partial rather than pretending the arm reached its target.

## Shared Skill Context

Action functions receive `controller` and directly use these public fields:

| Field | Contents and purpose |
|---|---|
| `observation` | Complete current cached observation; skills read robot state for trajectory compilation without modifying the observation |
| `timing` | This action's phase-timing object, passed to perception and planning functions |
| `diagnostic_directory` | This action's extra diagnostic output directory; `None` when diagnostics are disabled or the log directory is unavailable |
| `log` | This action's logger; `record(name, value)` saves planning and geometry summaries |

`run()` prepares these fields at the start of each call. `observation` comes from the unified robot session and is updated by execution receipts and final-observation reads; accessing it does not call simulator bridge. `timing`, `log`, and `diagnostic_directory` belong to the same action; disabling diagnostics does not disable basic logs.

`robot`, `memory`, and `settings` provide the robot computation model, held-object estimate, and current action configuration. `generator` provides grasp candidates on demand; `acquire_target()` uses box-guided depth geometry. The controller manages internal phases, observation identifiers, and execution receipts; skills participate through `set_phase()` and `execute_trajectory()`.

## Internal Results and Public Feedback

Action functions return dictionaries containing `status`; non-success results carry a `reason` code. Internal fields such as `planning` and `refinement` go to logs. `feedback.py` maps known codes to brief explanations through `REASONS` and provides phase-specific exception explanations through `PHASES`. Raw exceptions and tracebacks stay in logs.

The planner receives only a list of `TextContent` and `ImageContent`; JSON status is sent as a text block. See [API](api.md#planner-feedback) for the format. Robot communication uses only `RobotSessionClient.get_observation()` and `execute_trajectory()`. The host configures log directories; skill parameters come from `src/action_skills/config.toml`. See [code structure](../../../../README.md#package-layout) for overall layers.
