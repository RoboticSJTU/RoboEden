# RoboEden Robot

See the [installation guide](../../../docs/installation.md) for installation. The repository includes prebuilt FR3 full-robot/gripper modules for matching Linux x86_64 / CPython 3.11 environments; rebuilding VAMP is unnecessary. Build commands here are only for new models, explicit modifications, or incompatible platforms.


Load published robot and camera configurations from `runtime/resources/robots`, create robot objects, compute camera extrinsics with CUDA FK, convert segmentation masks or body-filtered object point clouds into sphere-based attachments, and access the `motion_planning` submodule. Voxel operations come from the sibling [pointcloud package](../pointcloud/README.md). Robot maintains the current body-filtered voxel/CAPT environment on demand; payload-filtered environments are derived independently.

| Item | Value |
|---|---|
| Distribution / Python import | `roboeden-robot` / `roboeden_robot` |
| Version / Python | `0.1.4` / `>=3.11` |
| Public entry points | `RobotRegistry`, `Robot`, `discover`, `ModelSpec`, `CameraConfig`, `VampEnvironment` |
| Motion-planning submodule | `roboeden_robot.motion_planning` through `robot.motion_planning` |

## Documentation

- [Robot API](docs/robot-api.md): Model loading, camera FK, observation conversion, and boundaries.
- [VAMP environment lifecycle](docs/robot-api.md#robotprepare_vamp_environment): On-demand base-cache updates, derived payload environments, and complete examples.
- [Motion Planning API](docs/api.md): Motion-interface parameters, results, exceptions, and complete FK/IK/payload-planning/trajectory-IK examples.
- [Build and development](docs/development.md): Configuration, native bindings, dependencies, CLI, and tests.
- [VAMP native layer](docs/vamp.md): CPU SIMD kernels, scenes, and native interfaces.

## Installation

Run from the repository root in a CUDA-enabled RoboEden environment:

```bash
source roboeden/tools/installation/activate.sh
python -m pip install -e runtime/libraries/pointcloud -e runtime/libraries/robot
python -m roboeden_robot list --robot-configs runtime/resources/robots
```

If dependencies are already satisfied, add `--no-deps --no-build-isolation`. Point-cloud fusion, motion FK/IK, and camera FK require CUDA-enabled PyTorch 2.7.1. VAMP collision checking and planning run on the CPU; model loading never compiles automatically. Published native bindings must match the current Python ABI; see the [development guide](docs/development.md) for recovery.

## Objects and calls

`robot.motion_planning` provides CUDA batch `fk` / `eefk`, collision-filtered `ik`, explicitly collision-unchecked contact `ik_kinematics`, multi-sequence `ik_track`, observation point-cloud filtering, single/batch `validate`, context-reusing batch motion checks [`validate_motions`](docs/api.md#motionplanningvalidate_motions), and time-bounded `plan_trajectory`.
Single-state FK still requires `(1,D)`. IK checks self-collision even without an external scene. CPU VAMP performs collision checks and search; complete planning includes endpoint checks, RRTC, simplification, densification, and final validation. Higher layers provide time parameterization, dynamics, and control execution.

```python
import numpy as np
from roboeden_robot import RobotRegistry

robot = RobotRegistry("runtime/resources/robots").robot()
q = robot.configuration(robot.limits.mean(axis=1))
poses = robot.camera_poses([q])  # (1,4,4) per configured camera
planning = robot.motion_planning
eef = planning.eefk([q])
print(robot.robot_id, list(robot.cameras), poses.keys(), eef.shape)
print(planning.validate([q]))
```

`camera_poses` defaults to the initial base pose in the camera configuration; explicitly supply the current `T_world_root` for a moving base. `observation_to_rgbd` automatically uses measured base pose and arm/finger joints from the observation.

Use `robot.configuration_from_observation(joints, reference_joints=None)` to preserve raw measurements and obtain an in-bounds planning reference: finite out-of-bounds values default to boundary projection, or a supplied complete valid reference configuration is used when bounds are exceeded. `reference_source` distinguishes measured / projected / provided_reference; the reference is not the current physical state. Camera/EEF FK in `observation_to_rgbd` and self-filtering still use measured joints; planning goals and trajectories retain strict limits. See the [observed-configuration API](docs/api.md#motionplanningconfiguration_from_observation).

## Simulator observation → voxel

The complete example below uses the current SAPIEN bridge default FR3, two RGB-D cameras, and the same published robot configuration. It requires a working SAPIEN/Vulkan environment and executes no joint motion.

```python
import numpy as np
from robot_interface import SimulatorBridge
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig
from roboeden_robot import RobotRegistry
from roboeden_pointcloud import voxelize, to_pointcloud, visualize_voxels, visualize_pointcloud

robot = RobotRegistry("runtime/resources/robots").robot()
with SimulatorBridge(PhysicsBackend(PhysicsConfig(image_width=64, image_height=48))) as bridge:
    observation = bridge.reset(seed=0)
    images = robot.observation_to_rgbd(observation)
    voxels = voxelize(images)
    T_root_world = np.linalg.inv(observation.robot_base_pose_world)
    points = to_pointcloud(voxels, T_target_world=T_root_world)
    voxel_figure = visualize_voxels(voxels)
    pointcloud_figure = visualize_pointcloud(points)
    print(len(images), voxels.device, len(voxels), points.shape)
    # voxel_figure.show() / pointcloud_figure.show() displays an interactive 3D view.
```

Bridge observations do not return ground-truth camera poses. Camera mounting configuration and FK determine `T_world_camera`: fixed world cameras use configured extrinsics directly, and robot-link-mounted cameras use `T_world_root @ T_root_parent(q) @ T_parent_camera`. Camera extrinsics/intrinsics in image extras are not read; intrinsics come from configuration and scale to actual image dimensions. Pixel-center offset uses observation metadata, falling back to configuration.

Generated voxels are in world coordinates. For planning, first use `to_pointcloud` to create an uncolored PCD in model-root coordinates, then call `planning.filter_self_from_pointcloud` using the acquisition-time `robot.observed_configuration.configuration`, also supplying the attachment when carrying an object. Save the filtered result and reuse that PCD across IK, trajectory IK, collision checks, and path planning within the same stage; do not refilter for candidate states. See the [stage point-cloud contract](../pointcloud/README.md#stage-point-clouds-for-motion-planning).

## Shared configuration

In [runtime/libraries/config.toml](../config.toml), `pointcloud.voxel_radius_m = 0.005` sets the voxel circumsphere radius; the independent `motion_planning.point_radius_m = 0.002` sets the default VAMP point-sphere radius and base body-filter radius. `motion_planning.interpolation.resolution` sets output-path densification. An explicit `point_radius` overrides configuration. Filtering and planning in a stage use the same point-sphere radius; collision radius is not inferred from `voxels.voxel_radius`. Configuration is read on every call.

## Depth-associated mask → attachment

First update the synchronized observation snapshot with `observation_to_rgbd`, then call `mask_to_attachment(mask, camera_name)`.
Internally the method uses saved depth, measured joints/EEF/base pose, and configured calibration; it accepts no simulator camera ground truth.
The mask must come from the specified camera in this latest observation; it contains neither 3D scale nor object pose.

```python
from robot_interface import SimulatorBridge
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig
from roboeden_robot import RobotRegistry
from roboeden_pointcloud import voxelize

robot = RobotRegistry("runtime/resources/robots").robot()
with SimulatorBridge(PhysicsBackend(PhysicsConfig(image_width=640, image_height=480))) as bridge:
    observation = bridge.reset(seed=0)
    frames = robot.observation_to_rgbd(observation)
    voxels = voxelize(frames)  # Preserve the original unfiltered color scene
    image = next(image for image in observation.images if image.name == "wrist")
    mask = selected_depth_mask  # Caller supplies a Boolean mask for this current camera frame.
    if mask.any():
        attachment = robot.mask_to_attachment(mask, "wrist")
        print(robot.attachment["spheres"].shape, robot.attachment["T_eef_object"])
        figure = robot.visualize_attachment(voxels)
        # figure.show() or figure.write_html("attachment.html") is controlled by the caller.
```

The caller supplies a depth-associated Boolean mask matching the current observation.
The output is `{"spheres": (N,4), "T_eef_object": (4,4)}`, accepted by the existing motion-planning interface.
This only binds observed geometry to the acquisition-time EEF; it neither verifies physical grasp nor automatically sets the planning attachment.
Successful generation updates the sphere model, EEF-relative transform, and generation-time world pose stored by Robot. `robot.attachment` returns an independent copy for explicit use in planning. Failure preserves the previous valid attachment; `robot.clear_attachment()` clears it.
`robot.visualize_attachment(voxels)` returns a Plotly 3D Figure overlaying saved collision spheres at their generation-time world pose on the original color Voxel, with local/full-scene views and legend toggles. It never filters, resamples, or modifies the input Voxel.
The original Voxel must come from the same observation and world frame; updating robot observations does not move this visualization snapshot aligned to the original scene.

The sphere model fills the observed-point convex hull, adaptively reducing radii inward; maximum protrusion relative to the observed hull defaults to **5 mm**.
There is no coverage-fraction threshold. The inward gap is configured independently as `max_uncovered_gap_m = 0.005`: the maximum uncovered distance from every valid mask-depth point to the sphere union must be strictly less than **5 mm**.
The gap must also be strictly less than `point_radius + robot.motion_planning.self_filter_extra_margin_m`. Generation uses the smaller bound and fails if it cannot be met.
Default filter expansion is `2 + 12.5 = 14.5 mm`; an explicit `point_radius` must match subsequent filtering.
The sphere model may be slightly smaller than the observed object; collision checks use the output spheres. Convex hulls fill concavities, and a single view does not recover invisible surfaces.
`self_filter_extra_margin_m` only affects point-cloud filtering; it is not automatically added to attachment collision radii. The inward-gap setting does not enlarge output spheres either.

```toml
[robot.attachment]
max_spheres = 4096
max_protrusion_m = 0.005
max_uncovered_gap_m = 0.005
```

`voxel_radius` is the initial grid-resolution reference, defaulting to the shared 5 mm circumsphere radius; output sphere radii depend on hull interior clearance and the protrusion bound.
The grid may be coarsened when the sphere budget is insufficient, but spheres are never silently truncated and geometric constraints are never relaxed.
Candidate spheres are reduced through coverage selection, redundancy removal, and local replacement. Output is a subset of valid candidates, not necessarily globally minimal.
Reduction also requires the entire volume of each original candidate sphere to lie within the output sphere model expanded by the actual gap bound.
See the [Robot API](docs/robot-api.md#robotmask_to_attachment) for the complete contract. Maintained regressions use package `tests/` and `tests/fixtures/`, not machine-local historical measurements or visualization exports.

See the [context interface](docs/contexts.md) for explicit observations, multi-view attachments, reusable planning environments, and accepted control targets. Initialize an incremental voxel environment with `prepare_voxel_context(filtered_voxels, T_root_world=...)`, then update with `update_voxel_context(ctx, next_filtered_voxels)`. The GPU computes integer-voxel differences and maintains CAPT IDs; only changed points reach the CPU. Lower-level `prepare_context(updatable_pointcloud=True, pointcloud=...)` and `update_pointcloud(context, remove_ids=..., add_points=...)` update affected leaves of one CAPT in place using stable point IDs.

Select camera mounting variants with `registry.robot(..., camera_config="cameras.json")`; mechanical models and native bindings remain the same. See [FR3 calibration](../../resources/robots/fr3_real/README.md) for a complete loading example.

Obtain static robot parameters through `robot.get_parameters()`, or before initialization through `Robot.load_parameters(configs, robot_id, camera_config=...)` without native/GPU loading. They include camera intrinsics/extrinsics, valid depth ranges, gripper open/close parameters, and reference joints; see the [complete contract](docs/robot-api.md#robotget_parameters--robotload_parameters). Action skills do not parse configuration files directly.

### Collision workspace

`Robot.prepare_vamp_environment()` reads `motion_planning.workspace_radius_m` from `runtime/libraries/config.toml` (default `1.5` metres) and passes only voxel centers inside the spherical workspace centered on the robot base to VAMP. Tree construction and incremental updates use the same bound; configuration changes rebuild the index. Raw RGB-D is not cropped. This environment excludes obstacles outside the sphere; deployment must ensure the configured workspace covers robot and payload motion.

## Project default

[robot.toml](../../robot.toml) is the sole maintained project selection. `load_selection()` reads the pointed-to profile; `RobotRegistry().robot()` and `Robot.load_parameters()` derive identity and paths from it. Explicit model names in source-model validation and legacy tests do not change this default.
