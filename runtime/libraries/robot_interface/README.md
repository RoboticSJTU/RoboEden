# robot-interface

The distribution and import names are `robot-interface` / `robot_interface`, version 0.2.1, Python ≥3.8.
See the [interface reference](../simulator_bridge/docs/api.md#public-types) for complete type signatures, exceptions, and recording formats, and [SAPIEN bridge](../simulator_bridge/README.md) for a complete executable backend example.

A shared Python contract for robot algorithms. Depends only on NumPy; includes no scenes, tasks, model resources, or simulator SDK. Algorithms accepting an externally injected `SimulatorBridge` need import only this package.

## Action conventions (v0.2)

`JointPositionCommand.positions` is always **N absolute arm-joint positions + a final normalized absolute gripper opening value**. Current revolute arm joints use rad; the final value is dimensionless, with 0 fully closed, 1 fully open, and intermediate values continuously interpolated in position. FR3 uses 8 dimensions, not 7 or 9.

```python
import numpy as np
from robot_interface import JointPositionCommand

def policy_step(bridge, obs):
    arm_target = obs.robot_state.joint_positions.copy()
    positions = np.r_[arm_target.astype(float), 0.5]  # Half-open gripper
    return bridge.step(JointPositionCommand(positions=positions))
```

Always provide the final value explicitly. Repeating a value maintains the same position target without accumulation. To retain the previous command target, retain its final value; to retain the current measured opening, use `obs.robot_state.gripper_position`. The actual opening may differ from the target because of contact, forces, or drive error.

There is no separate `gripper=` parameter or special "0 means hold" convention. Shape, finite values, the gripper [0,1] range, and arm position limits are validated before advancing physics; invalid inputs raise exceptions rather than being silently clipped.

## API

| Interface | Meaning |
|---|---|
| `reset(seed=None)` | Begin a new episode and return the initial Observation |
| `get_observation()` | Independent current snapshot; does not advance physics; materializes deferred depth after recording-only steps |
| `step(JointPositionCommand(...))` | Advance one control period and return StepResult |
| `supports_recording_steps` | Optional RGB-only capability; false when dense step recording is enabled |
| `step_recording(command)` | Advance one control period and return RGB-only RecordingStep; request complete RGB-D with get_observation at the boundary |
| `observation_revision` | Read-only cache revision; reset/step invalidate previous revisions; see Observation revision |
| `robot_info` | Available after reset; describes joint ordering, limits, and control period |
| `close()` | Idempotent resource release; create a new backend after closing |

`RobotInfo.joint_names` / `joint_position_limits [N,2]` describe only the arm; `action_names`, `action_limits [N+1,2]`, and `action_dim` describe the full action, including the final gripper value. `control_dt` is in seconds.

The interface is synchronous, single-threaded, and in-process. Physics pauses while algorithms compute; a single step does not guarantee that the target has been reached. Algorithms should resend targets and inspect feedback. Adapter packages also re-export the public types as the same classes, not structurally similar copies.

## Observation

| Field | Convention |
|---|---|
| `images` | `List[RGBDImage]`, with cameras distinguished by `name` |
| `image.rgb` | `uint8 [H,W,3]`, RGB, origin at the upper left |
| `image.depth` | `float32 [H,W]`, optical-axis Z depth in metres; valid values >0, invalid values 0 |
| `image.extras` | Extension dictionary; the SAPIEN bridge provides K, pixel-center offset, and optical-axis conventions, but no ground-truth camera pose |
| `robot_state.joint_names` | Arm-joint names and order |
| `robot_state.joint_positions` | Actual arm positions [N], in rad for current arms |
| `robot_state.joint_velocities` | Actual arm velocities [N], rad/s |
| `robot_state.gripper_position` | Measured normalized opening [0,1], not the previous command value |
| `robot_state.gripper_joint_positions` | Measured native gripper coordinates; interpret using joint names and order from the robot configuration; do not hardcode joint counts, units, or signs |
| `robot_base_pose_world` | float64 [4,4], `T_world_base`, translation in metres |
| `robot_base_link` | Base link corresponding to that transform |
| `step_index` / `sim_time` | Step count since reset / simulation seconds |
| `extras` | Extension dictionary; algorithms must not require scene-specific fields to exist |

RGB-D is pixel-aligned and uses OpenCV optical axes (right, down, forward). The robot package computes camera world poses from configuration and observed joint FK. Arrays are independent copies; modifying a returned observation does not affect the simulator or the next read.

`StepResult` contains `observation`, `reward`, `terminated`, `truncated`, `success`, and `extras`; `done = terminated or truncated`. The adapter defines task-specific termination semantics; algorithms must check `done`.

## Recording output

```python
from robot_interface import SimulatorBridge, OutputConfig
bridge = SimulatorBridge(backend, output=OutputConfig(
    enabled=True, directory='records', depth_min_m=0, depth_max_m=3))
```

Disabled by default; enabling requires Pillow. Creates unique `run_*/episode_*/` directories and saves the initial observation on reset; every successful step saves `input.json`, `output.json`, and each camera's `rgb.png`, `depth.png`, and `depth_m.npy`. Input contains only the complete `positions` vector. Recording schema is **3**; metadata explicitly defines action layout, gripper range, and joint order.

Depth PNGs are 8-bit grayscale previews over a fixed distance range, near bright and far dark; nonpositive/NaN/Inf values are black. Read metre-valued NPY files for precise computation. Outputs include normalized gripper state. Repeated get_observation calls do not write files. Write failures explicitly indicate that simulation has advanced; do not blindly resend the same action.

## Installation and validation

```bash
python -m pip install -e runtime/libraries/robot_interface
python -m pytest runtime/libraries/robot_interface/tests -q
```

## Maintaining a grasp when obstructed

`g=0` is a persistent closed-position target. When an object obstructs the gripper and its actual opening exceeds 0, position error continues to produce a closing drive force (subject to the drive-force limit); failure to reach the target does not automatically cancel it or reset the target to the current position. Continue stepping simulation and retain 0 as each action's final value to maintain clamping while moving the arm. Do not write the measured opening back as the new target, as this reduces position error and clamping force.

This is holding force generated by position drives, not specified constant-force control; contact, friction, weight, and drive-force limits determine whether the object can be retained. The interface uses synchronous stepping: simulation pauses when step is not called, but the position target is not cleared.

### Observation revision

`SimulatorBridge.observation_revision -> int` is a read-only, monotonically increasing in-process cache revision, initially 0. It increments before every backend reset/step call, invalidating old caches even if the backend or subsequent recording raises an error. Validation failures that do not call the backend do not advance the revision. get_observation does not change it. This revision is not a simulation step count or globally unique across bridge instances; pair it with a session ID for cross-instance identity. This synchronous interface is not thread-safe: all observation-affecting state changes must go through the same bridge, without directly modifying the backend; otherwise revision-based caching cannot be relied on.
