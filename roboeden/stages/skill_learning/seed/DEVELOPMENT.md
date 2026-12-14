# Code Structure and Runtime Flow

Use this layout in the Stage 3 run’s `agent_generated/` copy. The checked-in seed is read-only during campaigns, and Stage 4 evaluates a fresh snapshot of the explicitly selected source.

## Layers

- `action_tools` provides perception, candidate generation, motion planning, and held-object geometry; it sends no robot commands.
- `library_mcp` organizes action skills as manipulation and active perception, with single-call execution and unified feedback.
- `runtime` manages scene loading, simulation hosting, observation caching, whole-trajectory execution, communication, logging, and isolated resources.
- `task_planner` maintains one task session through Codex app-server and selects actions from RGB. Available actions come from MCP registration.
- `examples` demonstrates explicit MCP calls, not task planning.

Task-level action selection and outcome assessment belong to `task_planner`, not skills or computation modules.

## Perception and Planning

The three skills acquire target geometry as needed and reuse foundational packages for perception, IK, collision checking, and path planning. Candidates undergo inexpensive filtering before batched solving. Feasible plans enable action attempts; they do not prove task success.

Skill configuration specifies target-source cameras; all three skills are configured to use all robot cameras. This selection only restricts boxed-depth geometry and candidate sources; obstacle clouds use valid depth from all configured robot cameras. Observation distance margins constrain candidate viewpoints, not environment depth. RGB and valid depth are handled separately. Observed obstacles enter collision checking; unknown regions neither prove free space nor independently trigger a veto. Held-object poses and envelopes are geometry estimates; complete bottom surfaces, settling, or support proof are not execution prerequisites.

## Execution and Feedback

All three skills follow: acquire geometry → plan completely → compile trajectory → execute once. Path segments and gripper signals are concatenated before submission; execution performs no new perception or replanning.

Robot communication uses two session interfaces: `get_observation()` reads the final-step cache, and `execute_trajectory()` executes a complete trajectory and updates the cache. The native bridge runs on the host for initialization, execution, recording, and logging.

The shared controller manages configuration, state, execution receipts, and final observations. Each category's `tools.py` explicitly binds request types, configuration types, and action functions. Skills share `observation`, `timing`, `diagnostic_directory`, and `log`; the product path uses mandatory boxes and CPU depth geometry using current RGB-D. Grasping first clears the old held-object estimate, then plans from the current observation. Placement uses remembered gripper-relative geometry and current local depth, starting from measured robot state. Memory is an estimate, not proof of a secure grasp.

The planner receives only status, a brief explanation for non-success, and robot RGB grouped by phase: `before_return` and `after_return` for a return attempt, otherwise `final` only. `completed` means trajectory execution completed, not task success. Unknown command outcomes are not automatically resent.

## Configuration and Records

Skill-specific parameters come from developer configuration, not MCP inputs. The host supplies log locations. Basic logs contain inputs, configuration, planning, execution, timings, and returned images; extra geometry arrays and collision diagnostics are optional.

This directory contains implementation, configuration, and interface documentation; tests, experiments, logs, and reports live outside the packages. See [skill implementation](library_mcp/docs/development.md), [computation modules](action_tools/docs/development.md), and [runtime support](../../../../runtime/libraries/runtime/docs/development.md) for package relationships.

## Host and Task Sessions

`runtime.hosting.scene` loads robot_base scene bundles into the robot world frame; `hosting.host` manages simulation and inference services and publishes session connection information; `hosting.launch` reads session files and starts isolated skill workers. Only the host reads scene layouts; workers read public observations and configured resources.

`task_planner` submits the instruction and initial camera RGB to one model thread and continues decisions through native MCP returns. Each task retains the same thread, host, and skill memory. Budget stops and model-declared completion are recorded separately. See [task planner](task_planner/README.md) for runtime options and artifacts.
