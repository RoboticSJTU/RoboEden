# API Reference

Applies to `roboeden-simulator-bridge 0.2.5`. Import all public types below from `roboeden_simulator_bridge`; shared data and bridge classes are re-exported from `robot_interface`, without copying type definitions.

## Data conventions

World coordinates are Z-up, with lengths in metres, angles in rad, and time in seconds. `T_A_B` transforms coordinates from B to A. Cameras use OpenCV right/down/forward axes; depth is optical Z, not Euclidean distance to the camera. Arrays use NumPy; physics feedback has SAPIEN single-precision error, even when matrices are returned as float64.

The backend returns deep copies of `Observation` and `RobotInfo`. Modifying them does not change backend state. Frozen dataclasses prevent field reassignment, not mutation of their arrays or dictionaries. Input commands copy positions at construction; command arrays must not be modified concurrently during calls.

## PhysicsConfig

```text
PhysicsConfig(robot_dir=None, cameras=None,
             image_height=None, image_width=None, control_freq=20,
             physics_freq=2000, max_episode_steps=1000, near=0.01, far=10.0,
             arm_stiffness=1000000.0, arm_damping=2000.0,
             arm_drive_mode='acceleration', arm_force_limit=1000.0,
             joint_friction=0.0, gripper_stiffness=300.0, damping=40.0,
             default_scene=True, camera_config=None, fingertip_friction=0.7,
             gripper_close_force_n=None, gripper_hold_force_n=10.0, recording_rgb="auto")
```

Configuration is a frozen dataclass; construct it before creating the backend.

| Parameter | Type / default | Constraints and meaning |
|---|---|---|
| `robot_dir` | str / Path / None; project-selected package | None resolves repository `runtime/robot.toml` at construction (or the release fixture without a checkout). Explicit packages contain the source URDF, profile-selected cameras and required meshes; relative paths resolve against the working directory at reset |
| `camera_config` | str / Path / None; None | Camera JSON relative to robot_dir, or an absolute path within it; None uses cameras.json. Read at reset; paths outside the directory raise ValueError and missing files raise FileNotFoundError. Keep consistent with RobotRegistry.robot's camera_config |
| `cameras` | tuple[str,...] / None | None loads all configured cameras; explicit values must be nonempty and unique, with their order determining output image order |
| `image_height`, `image_width` | int / None | Positive integers; None uses each camera's configured dimensions; scales corresponding K rows |
| `control_freq` | int / 20 | Positive integer, Hz; simulation time per step is its reciprocal |
| `physics_freq` | int / 2000 | Positive integer, Hz; must be an integer multiple of control_freq |
| `recording_rgb` | str / `"auto"` | `"auto"` checks optional PyTorch CUDA interop once per scene for intermediate recording frames; `"cpu"` forces ordinary readback. Neither affects full RGB-D steps. |
| `max_episode_steps` | int / None, default 1000 | Positive integer truncates the episode when reached; None disables the step limit |
| `near`, `far` | float / 0.01, 10.0 | Metres, finite, with `0 < near < far` |
| `arm_stiffness`, `arm_damping` | float / 1e6, 2000 | Finite nonnegative native SAPIEN drive gains |
| `arm_drive_mode` | str / 'acceleration' | Only `acceleration` or `force` |
| `arm_force_limit` | float / 1000 | Finite positive native drive-limit parameter |
| `joint_friction` | float / 0 | Finite nonnegative native friction parameter for all active joints |
| `gripper_stiffness`, `damping` | float / 300, 40 | Finite nonnegative gripper force-drive stiffness and damping; force limit from source URDF effort |
| `fingertip_friction` | float / None, default 0.7 | Static and dynamic surface friction on collisions named `*_pad_collision` on configured finger-joint child links; finite and nonnegative. None preserves loaded materials. Unmarked robots are unchanged; ambiguous native shape mappings raise ValueError. Other finger surfaces, hand/arm, objects, restitution and drives are unchanged |
| `gripper_hold_force_n` | float / None, default 10.0 | For two prismatic fingers with sufficient URDF effort, exact `g=0` starts in position control, then switches to this finite positive inward effort per finger once both fingers travel less than 0.2 mm over 0.25 s, are off their closed stops, and contact the same movable object or articulated-link collision shape. The hold latches until a positive opening or reset. None disables the switch |
| `gripper_close_force_n` | float / None, default None | Legacy override: apply this finite positive inward effort per prismatic finger immediately for exact `g=0`, bypassing stall and contact detection. In either force mode, finger PD is disabled and the effort is added to passive compensation. Effort is not a guaranteed surface-normal contact force |
| `default_scene` | bool / True | Whether to create the default table and three blocks; ground and basic lighting are always created |

Numerical constraints are validated at construction; invalid values raise `ValueError`. Robot/camera names and resource contents are read and validated at reset. See the [development guide](development.md#robot-and-camera-configuration) for the complete resource-configuration format.

## PhysicsBackend

```text
PhysicsBackend(config=None, scene_builder=None, *, scene_setup=None,
               scene_definition=None, timing=None)
```

| Parameter | Type / default | Meaning |
|---|---|---|
| `config` | PhysicsConfig / None | None uses default configuration |
| `scene_builder` | callable / None | Calls `scene_builder(scene, numpy.random.Generator)` at reset; return value ignored; scene is a native SAPIEN scene |
| `scene_setup` | callable / None | Called with Scene and rng after standard construction; may update camera registration; return value ignored |
| `scene_definition` | SceneDefinition / None | Validated copy of a scene definition; None uses the configured scene |
| `timing` | object / None | Optional provider of a `span(stage)` context manager; independent of runtime, disabled by default |

`backend.prepare_recording_rgb()` is valid after reset. It returns `"cuda"` or `"cpu"` for this scene, using the current rendered buffers without advancing physics. Every camera must match its CPU-packed pixels before CUDA is selected. The first recording step calls it if the caller has not. A later GPU read failure switches to CPU for the same rendered frame and the remainder of the episode; CPU read failures still propagate. On CUDA, the combined timer is `gpu_pack_and_readback.<camera>` (includes synchronization and host transfer).

When enabled, timing records scene_initialization, render_update, each camera's render_camera/readback_camera/convert_rgb/convert_depth/camera_metadata, robot_state_readback, observation_copy, and physics_and_drives (drive setup plus physics substeps); the provider defines units and aggregation. Timing-call/I/O exceptions propagate; the provider must not modify scenes. Manager timings and ground truth are not added to Observation. Camera rendering is submitted at one physical state, then read back in the original order; readback_camera includes GPU waiting and is not purely PCIe copy time. RGB retains multiplication by 255, clipping to [0,255], and conversion to uint8; invalid depth remains 0. Conversion workspaces are reused by resolution and color dtype, holding only temporary floating-point channels and Boolean masks; Observation images own independent arrays, so later captures cannot overwrite returned snapshots. reset/close release workspaces. Construction only stores configuration and does not load SAPIEN. No task reward/success is provided. Instances implement all `SimulatorBackend` methods: `reset(seed=None)`, `get_observation()`, `step(command)`, `robot_info`, and `close()`, with the same semantics as the bridge below, but direct backend calls do not perform bridge recording.

## SimulatorBridge

```text
SimulatorBridge(backend, output=None)
bridge.reset(seed=None) -> Observation
bridge.get_observation() -> Observation
bridge.step(command) -> StepResult
bridge.supports_recording_steps -> bool
bridge.step_recording(command) -> RecordingStep
bridge.robot_info -> RobotInfo
bridge.output_directory -> pathlib.Path | None
bridge.close() -> None
```

| Parameter | Type / default | Meaning |
|---|---|---|
| `backend` | SimulatorBackend; required | Concrete backend; this package provides PhysicsBackend; the bridge uses the instance and closes it on close |
| `output` | OutputConfig / None | None disables recording; when enabled, the first reset creates the output directory |
| `seed` | int / None | Local NumPy RNG seed for reset; None uses an entropy source; does not guarantee bitwise cross-platform GPU-physics determinism |
| `command` | JointPositionCommand; required | Complete N+1 absolute-position command |

- `reset` rebuilds robots, cameras, and objects, resetting the step count to zero; repeated resets begin new episodes and invoke scene callbacks again.
- `get_observation` returns an independent snapshot from the latest reset/step without advancing physics or rerendering.
- `step_recording` is optional, unavailable with dense `OutputConfig` recording. It advances the same physics but returns `RecordingStep(frame, terminated=False, truncated=False)`, where `RecordingFrame(images, step_index, sim_time)` contains `RGBFrame(name, rgb)` values, not RGB-D observations. Consumers must not mutate recording pixels. On completion/interruption, `get_observation` reads the final frame's deferred depth and measured robot state without another render or simulation step. Ordinary `step` retains full RGB-D each step. Both step methods invalidate `observation_revision` before calling the backend.
- `step` validates dimensions, finite values, gripper range, and arm limits, then advances `physics_freq/control_freq` physics substeps and captures fresh images/state. Arm substep targets are linearly interpolated; the gripper continuously applies position drives.
- `robot_info` is available after reset and includes arm-joint ordering, limits, and control period.
- `output_directory` is None if recording is disabled or no recorder has been created, otherwise the unique run directory.
- `close` is idempotent; a closed backend cannot be reused and must be replaced with a new instance. `with SimulatorBridge(...) as bridge` closes on exit but does not automatically reset on entry.

**Failure semantics:** step is disallowed before reset, after close, or after episode truncation. Configuration/action errors raise before advancing physics. Native physics/rendering exceptions may occur after partial operations, so rollback cannot be assumed; inspect state or reset. Failed scene construction during reset releases the scene; retry after fixing resources. If step recording fails with recording enabled, a contextual RuntimeError is raised after simulation has advanced; do not blindly resend the same action.

## Public types

These signatures match `robot_interface`; except for JointPositionCommand, dataclasses do not validate data manually constructed by callers.

```text
JointPositionCommand(positions)
RGBDImage(name, rgb, depth, extras=<new empty dictionary>)
RobotState(joint_names, joint_positions, joint_velocities,
           gripper_joint_positions, gripper_position, extras=<new empty dictionary>)
Observation(images, robot_state, step_index, sim_time,
            robot_base_pose_world, robot_base_link, extras=<new empty dictionary>)
RobotInfo(joint_names, joint_position_limits, control_dt)
StepResult(observation, reward, terminated, truncated, success, extras=<new empty dictionary>)
```

| Type / field | Shape and semantics |
|---|---|
| `JointPositionCommand.positions` | Input array-like `(N+1,)`, converted to independent float64; final g∈[0,1], first N entries absolute arm-joint angles. FR3 N=7. Construction rejects nonfinite values, fewer than two entries, and out-of-range g; the backend rejects wrong dimensions and joint-limit violations. |
| `RGBDImage.name` | Configured camera name |
| `RGBDImage.rgb`, `depth` | RGB uint8 `(H,W,3)` and float32 `(H,W)` depth in metres; invalid pixels have depth 0 |
| `RGBDImage.extras` | `K`: `(3,3)` intrinsics scaled to output dimensions; `camera_axes='opencv'`; `invalid_depth=0.0`; `pixel_center_offset=0.5`. Does not include `T_world_camera`. |
| `RobotState.joint_names` | tuple[str,...], arm-only order, consistent with RobotInfo |
| `joint_positions`, `joint_velocities` | `(N,)` measured arm angles/angular velocities, SAPIEN floating-point feedback, in rad and rad/s |
| `gripper_joint_positions` | `(G,)` measured native gripper positions in configured gripper_joint_names order; units determined by URDF |
| `gripper_position` | float; normalize each finger against closed/open endpoints, average, and clip to [0,1]; may differ from target |
| `Observation.images` | list[RGBDImage], in selected-camera order |
| `robot_state`, `step_index`, `sim_time` | RobotState, nonnegative step count since reset, and `step_index/control_freq` seconds |
| `robot_base_pose_world`, `robot_base_link` | Measured float64 `(4,4)` `T_world_base` and the corresponding URDF base-link name |
| `RobotInfo.joint_names`, `joint_position_limits`, `control_dt` | Arm order, `(N,2)` lower/upper limits, control-period seconds |
| `RobotInfo.action_names`, `action_limits`, `action_dim` | Read-only properties: names with `gripper` appended, `(N+1,2)` limits with `[0,1]` appended, and N+1 |
| `StepResult` | New observation; this backend uses reward=0, terminated=False, success=False; truncated=True at the step limit; done is terminated or truncated |
| `StepResult.extras` | `gripper_target`: this step's target g; `gripper_native_target`: mapped `(G,)` native positions |

Observation and RobotState extras default to empty dictionaries; custom backends may extend them, but callers cannot assume task ground truth exists. Camera extrinsics come from robot-package FK.

`SimulatorBackend` is an abstract class requiring the five lifecycle interfaces of the same names. Instances must satisfy the control/snapshot contracts above; this package does not validate arbitrary third-party backends' physics behavior.

## OutputConfig and recording

```text
OutputConfig(enabled=False, directory='bridge_records', depth_min_m=0.0, depth_max_m=3.0)
```

| Parameter | Type / default | Meaning |
|---|---|---|
| `enabled` | bool / False | Whether to write each step to disk |
| `directory` | str / Path / 'bridge_records' | Output root; first reset resolves relative paths and creates a unique run_* subdirectory |
| `depth_min_m`, `depth_max_m` | float / 0, 3 | Depth-preview interval, finite with `0 <= min < max` |

Recording requires Pillow. Each reset creates `episode_XXXXXX` under the run directory and writes schema 3 `metadata.json` and `reset/output.json`; each step writes `step_XXXXXX/input.json`, `output.json`, and per-camera `rgb.png`, `depth.png`, and `depth_m.npy`. Camera subdirectories use numeric indices; JSON stores their names. Grayscale depth PNGs are previews only; computation uses NPY. Repeated reads do not write files; recordings contain no ground-truth camera poses.

## Exception table

| Exception | Trigger |
|---|---|
| `TypeError` | Command is not JointPositionCommand, or an input type cannot be converted to the required numeric type |
| `ValueError` | Invalid configuration numbers, poses, action dimensions/limits, camera selections, robot-joint mappings, or resource constraints |
| `RuntimeError` | Lifecycle errors, URDF loading failures, or recording failures after advancing simulation |
| `FileNotFoundError` / `OSError` | Missing resources, path errors, or write failures |
| `ImportError` | Unavailable runtime or optional recording dependencies |
| JSON, XML, `KeyError`, native SAPIEN exceptions | Configuration parsing/missing fields and native physics/rendering errors, preserving underlying context |

Exception messages are diagnostic, not stable error codes. Valid episode truncation uses `StepResult.truncated`, not an exception; a subsequent step attempt raises a lifecycle error.

### `PhysicsBackend.scene`

After successful reset, returns the current `roboeden_sapien.Scene`, sharing one physical scene with the robot, cameras, and bridge. Reading before reset or after close raises RuntimeError. The robot is registered as `robot`; cameras use configured names. Scene objects and diagnostic cameras can be added dynamically; see the [Scene API](../../sapien/docs/api.md) for the complete contract.

Advance controlled scenes only through bridge.step; do not independently step Scene or set `robot` joint drives. get_observation returns the latest synchronized snapshot; scene changes appear in images captured at the next step. reset closes the old Scene and invalidates all old native handles.

Gripper endpoints are read first from cameras.json's gripper_closed_positions / gripper_open_positions, which must be present together. If both are absent, endpoints come from open / close in the adjacent robot_config.json's graspgenx_config, ordered by gripper_joint_names; names must match exactly. Joint lower/upper limits are not used to guess opening direction.

## Scenes and recording

`PhysicsBackend.scene` provides the current native SAPIEN scene, supporting `SceneDefinition`, `scene_setup`, and multiview CameraFrames. See [SceneVideoRecorder](../../sapien/docs/video.md) for recording.

## Accepted-target feedback

Successful step results include arm_target (an owned arm-target array), gripper_target (normalized target), and command_id (the increasing step index within the current episode) in StepResult.extras. They describe submitted targets whose execution was accepted, not measurements confirming arrival; IDs restart after episode reset and must not be reused across episodes.

## Valid depth ranges

If PhysicsConfig.robot_dir contains robot_config.json, the default camera file is its `cameras` value (explicit camera_config takes precedence). `camera_depth_ranges_m` maps camera names to `[min_m,max_m]`; optical-axis Z in metres, inclusive endpoints, finite with `0 < min < max`. Unknown cameras/invalid ranges raise ValueError at reset before scene construction, rather than silently disabling filtering. Undeclared cameras and explicit legacy fixtures without a main configuration retain no-range-clipping behavior; additional management cameras do not inherit other cameras' depth ranges.

Capture filters each camera separately; only visible-surface, finite positive depths inside its range remain, with all other values set to float32 0. RGB is unchanged, and near/far remain rendering clipping planes rather than being replaced by depth-validity ranges. RGBDImage.extras contains depth_range_m (tuple or None) and invalid_depth=0.0. Conversion reuses Boolean scratch space without per-pixel Python loops; outputs remain independent arrays without aliases to reused buffers.

The current FR3 profile uses its declared camera ranges (or no clipping when undeclared), selected by the [unified launch configuration](../../../../roboeden/stages/skill_learning/seed/config.toml). Robot's CameraConfig.depth_range_m and get_parameters() expose the same value. After range changes, reset the bridge and rebuild the corresponding Robot/controller; do not mix old camera snapshots.
