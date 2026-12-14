# RoboEden Simulator Bridge

`roboeden-simulator-bridge` **0.2.5**, Python namespace `roboeden_simulator_bridge`, supports Python 3.11+.
Provides synchronous in-process robot control through a native SAPIEN + PhysX scene backend: scene resets, RGB-D and joint-state reads, joint-position targets, environment stepping, per-step input/output recording, and resource release.

Public types share the same definitions as [robot-interface](../robot_interface/README.md). In a source deployment, the default robot comes from repository-root `runtime/robot.toml`; a complete custom robot resource directory and scene-construction callback may also be supplied.

## Installation

The physics backend requires SAPIEN 3.0.3 and a working Vulkan rendering device and drivers; the validation environment is Linux x86_64, Python 3.11, and an NVIDIA GPU. Importing the package does not create scenes, start rendering, compile, or download resources. PyTorch/CUDA are optional accelerators for recording-only RGB readback, not prerequisites for simulation. MCP is not required.

From the repository root, using a configured Python environment:

```bash
python -m pip install -e runtime/libraries/robot_interface -e runtime/libraries/sapien -e 'runtime/libraries/simulator_bridge[recording]'
```

Add `--no-deps --no-build-isolation` if all dependencies are installed. Wheels include an explicit FR3 release fixture and do not require the repository root as the working directory after installation. Callers provide custom object files.

## Complete example

```python
import numpy as np
from roboeden_simulator_bridge import (
    PhysicsBackend, PhysicsConfig, SimulatorBridge, JointPositionCommand,
)

config = PhysicsConfig(image_width=64, image_height=48, max_episode_steps=20)
with SimulatorBridge(PhysicsBackend(config)) as bridge:
    observation = bridge.reset(seed=0)
    target = observation.robot_state.joint_positions.astype(float)
    target[0] += 0.01
    for _ in range(20):
        result = bridge.step(JointPositionCommand(np.r_[target, 0.5]))
        observation = result.observation
        if result.done:
            break
    print([image.name for image in observation.images])
    print(observation.robot_state.gripper_position, observation.sim_time)
```

Commands contain **N absolute arm-joint positions + 1 normalized absolute gripper opening**. The bundled FR3 uses 8 command dimensions (seven arm targets and one normalized opening); `g=0` closes and `g=1` opens; repeated commands retain the target. Actual positions come from physics feedback and may not reach targets because of collisions or drive-force limits. One `step` advances one control period; physics pauses while algorithms compute.

By default, full closure (`g=0`) uses the same spring-damper position drive as every other opening. A blocked finger presses toward its calibrated closed position, subject to the URDF effort limit; the command does not prescribe a fixed contact force. Constant force is available only by explicit [configuration](docs/api.md).

RGB is `uint8 (H,W,3)` and depth is `float32 (H,W)` optical-axis Z in metres, pixel-aligned. **Observation does not return ground-truth camera poses**; use [robot's observation_to_rgbd](../robot/docs/robot-api.md) to compute extrinsics from measured joints, base pose, and camera mounting configuration before passing data to pointcloud or grasping. `get_observation()` does not advance simulation and returns an independent copy of the latest capture.

For host-side RGB video, `bridge.supports_recording_steps` advertises optional `step_recording(command)`. It advances identical physics and returns a `RecordingStep` containing an RGB-only `RecordingFrame`, not an `Observation`. Call `get_observation()` at completion or interruption to materialize complete current RGB-D without advancing or rendering again. Recording-frame arrays are read-only to consumers. Ordinary `step()` is unchanged; enabling `OutputConfig` dense recording disables this optional path so no intermediate depth is lost. Scene observation continues using ordinary steps.

The recording path automatically checks CUDA RGB8 against the CPU result for every camera before the first recording command. When available, only packed RGB8 is copied to host memory. Set `PhysicsConfig(recording_rgb="cpu")` to opt out. A failed probe or later CUDA read uses CPU readback without skipping frames or replaying motion.

## Features and boundaries

- `PhysicsConfig` / `PhysicsBackend`: robot resources, cameras, physics/drive configuration, and the SAPIEN backend.
- `SimulatorBridge`: unified `reset`, `get_observation`, `step`, `robot_info`, and `close`, with context management.
- `OutputConfig`: optional stepwise JSON, RGB PNG, depth-preview PNG, and raw depth NPY recording; no automatic video encoding.
- `scene_setup(scene, rng)` / `SceneDefinition`: scene construction shared by both backends.
- `scene_builder(scene, rng)`: SAPIEN-specific native scene callback, with a local RNG controlled by seed.
- Public data types: `JointPositionCommand`, `Observation`, `RGBDImage`, `RobotInfo`, `RobotState`, and `StepResult`; the abstract backend protocol is `SimulatorBackend`.

The default scene has no task reward or success assessment: `reward=0`, `success=False`, and `truncated=True` at the step limit. IK, path planning, time parameterization, object semantics, and task policies belong to callers. Use the interface sequentially on one thread; concurrent operations on the same scene are unsupported.

See the [API Reference](docs/api.md) for detailed contracts and the [development guide](docs/development.md) for configuration, resources, implementation, and tests.

After reset, `backend.scene` returns the current `roboeden_sapien.Scene` for adding objects/cameras and reading diagnostic state. Advance robot scenes only through bridge.step; reset closes the previous Scene and invalidates old handles.

## Scenes and recording

`PhysicsBackend(..., scene_definition=SceneDefinition(...))` uses public scene declarations to construct objects and cameras; `scene_setup(scene, rng)` can add management-side configuration. PhysX advances actions, and controllers use only bridge observations.

For multiview recording, [SceneVideoRecorder](../sapien/docs/video.md) can capture `backend.scene` or reuse rendered CameraFrames without changing OutputConfig data recording.

`PhysicsConfig(max_episode_steps=None)` disables the episode step limit; an explicit positive integer retains step-based truncation, and the default remains 1000.

Select camera variants with `PhysicsConfig(robot_dir=..., camera_config="cameras.json")`; Robot uses the same file for FK/projection. See [FR3 calibration](../../resources/robots/fr3_real/README.md) for an example.

Valid depth ranges are configured through robot_config.json / camera_depth_ranges_m in the selected robot_dir. Out-of-range, nonfinite, and nonpositive depths become 0; RGB and rendering near/far remain unaffected. See the [unified configuration](../../../roboeden/stages/skill_learning/seed/config.toml) for the default reconstruction deployment and the [API](docs/api.md#valid-depth-ranges) for parameters and boundary contracts.

`PhysicsConfig()` follows the project robot selector when a checkout is available. Its generic demonstration table/blocks are robot-base-relative; original-scene hosts always pass an explicit scene and disable that demo. A standalone wheel without a checkout can use its bundled release fixture or an explicitly supplied package. See [robot selection](../../../docs/robot-selection.md).
