# Building and development

Applies to `roboeden-simulator-bridge` 0.2.5, namespace `roboeden_simulator_bridge`.

## Architecture and runtime environment

[robot-interface](../../robot_interface/README.md) provides `SimulatorBridge`, public data types, and the recorder; `PhysicsBackend` implements that protocol, and `PhysicsConfig` describes physics and camera configuration. Imports load lightweight Python dependencies only; SAPIEN initializes at the first `reset`. Calls are synchronous, single-threaded, and in-process; physics pauses during computation.

The supported runtime is Python ≥3.11, SAPIEN 3.0.3, NumPy 1.x, SciPy, and a Vulkan driver supporting SAPIEN rendering. This repository's acceptance environment is Linux x86_64, Python 3.11, and an NVIDIA GPU. Pillow is optional for recording. PyTorch with CUDA is optional and imported only when probing recording acceleration; MCP and model weights are not required.

`backend.py` handles loading, drives, capture, and lifecycle; `assets/fr3_real` contains the default FR3 URDF, meshes, SRDF, and camera configuration and can be installed with the wheel. See [asset information](../src/roboeden_simulator_bridge/assets/fr3_real/README.md) for resource licensing.

## Robot and camera configuration

`PhysicsConfig.robot_dir` points to a directory containing `robot.urdf` and `cameras.json`; optional `robot.srdf` specifies disabled self-collision pairs. URDF meshes must be inside that directory and use the original nonsphere-approximated physics model. Runtime does not automatically read robot configurations from other directories or replace the bundled model.

`cameras.json` defines these fields:

| Field | Contract |
|---|---|
| `arm_joint_names` | Arm-joint names in control order |
| `gripper_joint_names` | Gripper-joint names in endpoint-array order |
| `gripper_closed_positions` / `gripper_open_positions` | Optional and must be provided together; native closed/open positions for each gripper joint, in metres for prismatic joints and radians for revolute joints |
| `reference_joint_positions` | Initial native joint positions, mapped by joint name |
| `base_link` | Base-link name |
| `initial_robot_base_pose_world` | `T_world_base`, a 4×4 rigid matrix |
| `cameras` | Array of camera records described below |

Both joint groups must be duplicate-free and together cover all movable joints; initial positions and gripper endpoints must satisfy URDF limits. Each camera contains a unique `name`, `parent_link`, `intrinsics` (`width`, `height`, `K`), and `extrinsics.T_parent_camera`. `parent_link="world"` denotes a fixed world camera; other values denote mounted robot links. Only undistorted pinhole models are supported; input transforms use OpenCV right/down/forward optical axes. Image-resolution overrides scale K proportionally without changing the field of view.

The bridge outputs RGB, optical-axis Z depth, K, and pixel-center offset, but no ground-truth camera world poses. When computing FK with the [robot package](../../robot/README.md), ensure both sides use consistent models, camera mounts, and joint mappings; official robot_configs subdirectories can be used directly. If cameras.json omits gripper endpoints, they are read from graspgenx_config in the adjacent robot_config.json, taking endpoints from its open / close dictionaries in gripper_joint_names order.

## Physics control

RGB-D capture first submits rendering for all cameras, then reads them back in configuration order; physics does not advance during capture, so all cameras observe one state. RGB conversion reuses a 2D floating-point workspace by channel, and depth validity calculations reuse a Boolean workspace. Workspaces are shared by image size and color dtype and cleared at reset/close; returned RGB/depth arrays are independently allocated and cannot reference temporary workspaces. Conversion preserves multiplication by 255, truncation, and clipping semantics, optical-axis Z, and zero invalid depth.

Timing can separate `render_camera.<name>`, `readback_camera.<name>`, `convert_rgb.<name>`, `convert_depth.<name>`, `camera_metadata.<name>`, and `robot_state_readback`. Readback includes waiting for GPU completion; submission ordering does not promise concurrent rendering underneath. Nested span durations cannot simply be summed.

Default control frequency is 20 Hz and physics frequency is 2000 Hz. Arms use acceleration drives (stiffness=1e6, damping=2000, force_limit=1000), with active-joint friction 0; grippers use force drives (stiffness=300, damping=40), with force limits from URDF effort. See the [API](api.md#physicsconfig) for all configurable parameters. This is idealized position-servo configuration, not equivalent to real actuator performance.

Arm speed for newly compiled skill paths comes from `motion_planning.execution.joint_speed_rad_s` in the [shared config](../../config.toml) (0.6 rad/s). This does not retime already sampled commands, gripper holds, or either clock. Integer control steps and close waypoints can limit the speedup.

Each control period linearly interpolates arm position targets and supplies matching velocities. For substepped, damped acceleration drives, the position sample is taken three quarters of the way through each physics tick to reduce feed-forward tracking lead. The exact endpoint is installed before returning. The [native FR3 regression](../../../tests/test_arm_speed_tracking.py) checks measured motion speed and control-boundary error on the same path at 240 and 2000 Hz. Each physics substep compensates gravity and Coriolis forces. Normal `step` does not use `set_qpos`. SRDF disabled pairs apply for all reason values; enabled robot–environment contacts remain active.

Normalized gripper value `g` maps to `q_closed + g * (q_open - q_closed)`. At exact `g=0`, the fingers begin with the same spring-damper position drive. The shared simulator backend then switches a supported two-prismatic-finger gripper to 10 N of inward actuator effort per finger if both fingers remain within a 0.2 mm position range over 0.25 s of continuous closure, are above the closed stops, and both load the same movable object (or the same collision shape on a movable articulated link). Empty closures, one-sided contact, and static fixtures do not trigger the switch. The finger drives are disabled while holding. Holding persists across trajectory batches while commanded `g=0`; any positive command releases the latch and restores position control. Scene reset also clears it, and new checkpoints preserve it. Do not feed the measured opening back as the target.

Leave `gripper_close_force_n` unset for the default policy. To reproduce an immediate constant-force experiment, set a positive force per prismatic finger in the agent configuration. Exact `g=0` then disables the position drives immediately, without any contact or stall check. A standalone Python fixture can use `PhysicsConfig(gripper_hold_force_n=None)` to retain position control throughout.

```toml
[simulation]
gripper_close_force_n = 50.0
```

This changes simulation control physics, not the action schema: existing full-close commands and complete trajectories remain valid. Record the new source/config binding and preserve old evidence. An old native parent used for a controlled new-physics comparison requires an explicitly labeled, narrowly allowlisted derivative and readback validation; never overwrite its original binding or claim unchanged physics.

`PhysicsConfig.fingertip_friction` defaults to 0.7 for both static and dynamic friction on explicitly named `*_pad_collision` primitives on configured finger links. The bundled FR3 has one such pad per finger. Only those two collision shapes receive new materials; restitution, proximal finger surfaces, hand/arm, scene objects, drive gains and force limits are retained. Robots without named pads are unchanged, and None disables this override. Material changes take effect on scene construction/reset, not by editing a running host's source. Treat a host reload as a new physical version; preserve old evidence and do not bypass checkpoint source bindings.

## Custom scenes

`scene_builder(scene, rng)` is called once per reset; `rng` is a NumPy Generator created from the reset seed. `default_scene=False` disables the built-in table and blocks while retaining ground and lighting. This example requires no external assets:

```python
import sapien
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge

def build_scene(scene, rng):
    actor = scene.create_actor_builder()
    actor.add_box_collision(half_size=[0.02, 0.02, 0.02])
    actor.add_box_visual(half_size=[0.02, 0.02, 0.02])
    actor.initial_pose = sapien.Pose([float(rng.uniform(0.4, 0.5)), 0, 0.5])
    actor.build(name='sample')

with SimulatorBridge(PhysicsBackend(PhysicsConfig(default_scene=False), build_scene)) as bridge:
    observation = bridge.reset(seed=0)
    print(observation.step_index, len(observation.images))
```

Scene callbacks use native SAPIEN and own asset axes, mass, friction, and collision decomposition. Callback failure releases the incomplete scene and propagates the exception.

## Building, testing, and recording

Run from the repository root in an environment with Vulkan rendering:

```bash
python -m pip install -e libraries/robot_interface -e libraries/sapien -e 'libraries/simulator_bridge[test,recording]'
python -m pip wheel --no-deps libraries/simulator_bridge -w runs/validation/bridge-wheels
python -m pytest libraries/robot_interface/tests -q
python libraries/simulator_bridge/examples/joint_target.py --record --output-dir runs/validation/bridge-records
```

Tests cover lightweight imports, identity-preserving type re-exports, RGB-D/projection, snapshot isolation, gripper opening/persistent obstructed clamping, seven-axis target tracking, limits, truncation, reset, close, SRDF contact rules, randomized callbacks, and recording. Native rendering/contact tests require a real GPU, not mocks.

Isolated-installation acceptance must load wheels outside the source directories, check the URDF, cameras, and all mesh references under `assets/fr3_real`, and then actually reset/step. The bridge requires no locally compiled extension; SAPIEN is a separate binary dependency.

Split Panda OBJs use `materials.mtl` in the same directory; diffuse colors correspond to each visual component's color in `robot.urdf`. Meshes and material libraries must be packaged together in the wheel, not just the OBJs. External textures must also remain with their visual assets and resolve during native SAPIEN simulator asset checks.

The recorder saves schema 3 JSON, RGB PNG, depth-preview PNG, and metre-valued NPY, without automatically encoding video. Callers specify directories, uniquely named per run/episode. Recording errors may occur after physics has advanced, so actions cannot simply be resent; see the [API](api.md) for complete failure semantics.

`roboeden-sapien` provides scene and camera factories; the bridge retains robot drives and synchronous Observation conversion. Formal regressions cover the default scene and released robot_configs; Python installations must also supply `libraries/sapien`.

## Geometry adapter

`_setup.prepare_scene` parses and validates URDFs, gripper calibration, cameras, and default objects, then constructs
`SceneDefinition`. The Physics backend uses this declaration and the SAPIEN scene-building path. Physics, RGB-D, lifecycle, and recording require actual SAPIEN validation; quick numerical/configuration checks do not initialize the simulator.

Depth-range parsing reuses roboeden-robot camera-metadata validation without loading native planning backends. During depth conversion, `_capture.py` reuses existing Boolean scratch space for inclusive range comparisons; RGB conversion and render clipping remain independent. Validation covers boundaries, adjacent float32 values, NaN/Inf, unchanged inputs, and output ownership; actual SAPIEN validation must render near/mid/far surfaces at 1920×1080 and compare raw buffers. Historical validation records are archived and do not prove the current version has passed.

To verify CUDA recording rather than silently exercising the CPU fallback, run
the native equivalence and mid-trajectory failure tests from the repository root:

```sh
ROBOEDEN_NATIVE_TESTS=1 ROBOEDEN_CUDA_RECORDING_TESTS=1 python -m pytest -q libraries/runtime/tests/test_recording_steps_native.py
```
