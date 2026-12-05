# Shared Libraries

See the [installation guide](../docs/installation.md) for the unified installation procedure. The repository includes precompiled modules for the complete Panda robot and gripper; use them directly on a compatible Linux x86_64 / CPython 3.11 environment without recompiling VAMP. The build commands in this document are only for new models, explicit modifications, or incompatible platforms.

This directory provides Python APIs. The inference runtime also provides explicitly launched persistent local workers that applications or action skills can compose. Model resources, robot configurations, and assets are managed separately; imports do not download resources, start services, or compile code.

| Package / namespace | Functionality and official documentation | Main compute backend |
|---|---|---|
| `roboeden-sapien` / `roboeden_sapien` | [Scenes, objects, URDFs, cameras, and physics operations](sapien/README.md) | SAPIEN / Vulkan |
| `roboeden-simulator-bridge` / `roboeden_simulator_bridge` | [Synchronous physics stepping, RGB-D, joint states, and recording](simulator_bridge/README.md) | SAPIEN / Vulkan |
| `roboeden-robot` / `roboeden_robot` | [Robot configuration, camera/gripper FK, attachments, and motion planning](robot/README.md) | CUDA FK/IK, CPU SIMD VAMP |
| `roboeden-pointcloud` / `roboeden_pointcloud` | [RGB-D → colored voxels → uncolored point clouds and visualization](pointcloud/README.md) | CUDA PyTorch / Plotly |
| `roboeden-grasping` / `roboeden_grasping` | [Collision-filtered grasp candidate generation and visualization](grasping/README.md) | CUDA geometry, CPU SIMD VAMP, GraspGenX fallback network |
| `roboeden-inference-runtime` / `roboeden_inference_runtime` | [GraspGenX reuse across tasks](inference_runtime/README.md) | Local Unix socket / corresponding model backend |
| `robot-interface` / `robot_interface` | [Backend-neutral data and control contracts](robot_interface/README.md) | NumPy; optional Pillow for recording |
| `roboeden-runtime` / `roboeden_runtime` | [Shared full-trajectory execution, observations, IPC, and explicit simulation hosts](runtime/README.md) | robot_interface / optional SAPIEN |

## Installation

Use Python 3.11, working CUDA PyTorch 2.7.1, and a Vulkan environment. See [dependencies](../docs/dependencies.md) for pinned model dependency source revisions and restoration instructions. Restore the `third_party/GraspGenX` source trees before installing local packages; prepare weights separately only when their inference functionality is needed. From the repository root, in an environment with dependencies already available:

```bash
python -m pip install --no-deps --no-build-isolation \
  -e libraries/robot_interface -e libraries/sapien -e libraries/simulator_bridge \
  -e libraries/pointcloud -e libraries/robot \
  -e libraries/grasping -e libraries/inference_runtime -e libraries/runtime
```

`--no-deps` applies only to a prepared environment; each package's `pyproject.toml` defines its full dependencies. Each package can be built into a wheel independently; provide explicit paths to precompiled robot models, weights, and VAMP/network source resources as described in the corresponding development documentation. Installing wheels does not prepare GPU or external resources.

## Composition conventions

Simulator observation → `robot.observation_to_rgbd` (extrinsics computed from configuration and FK) → `pointcloud.voxelize` → `to_pointcloud` → `motion_planning.filter_self_from_pointcloud`. Subsequent IK, collision checking, and planning within the same stage reuse the filtered PCD. Depth-associated masks can be passed to grasping or robot attachment generation APIs.

Cameras use OpenCV right/down/forward axes, lengths are in metres, and `T_A_B` transforms coordinates from B to A. The simulator's RGBDImage and pointcloud's RGBDImage serve different responsibilities and are converted through `observation_to_rgbd`; do not interchange them merely because their names match. Joint ordering follows the selected model configuration.

## When configuration takes effect

[config.toml](config.toml) controls algorithm parameters; upper-level applications manage their own roles, models, and concurrency settings. Development installations share the TOML source file; compute-package wheels include a build-time snapshot. To use a unified deployment configuration, explicitly pass the same `config_path` to each entry point. The bridge uses `PhysicsConfig` and robot camera JSON files.

| Entry point | Read timing and required action after changes |
|---|---|
| Direct pointcloud, robot planning, or grasping calls | Relevant compute calls read TOML; existing point clouds/planning contexts do not update automatically and must be regenerated. Rebuild corresponding objects after robot model, calibration, or gripper resource changes |
| Persistent inference worker | Connecting to an existing worker does not refresh its initialization snapshot; requests follow the underlying package's read rules. For code, weight, or construction-configuration changes, the manager must stop the worker when no requests are active and then reconnect |

Do not change shared configuration during an action, to avoid mixing old and new parameters; record the effective configuration and version for each new run. Reestablish the corresponding session connection after changing a model service. Voxel bounding-sphere radii and VAMP point-sphere radii are configured independently.


The example pick/place skills use the shared `motion_planning.tracking.cartesian_spacing_m=0.02` (20 mm) as the maximum distance between straight-line IK targets and `motion_planning.execution.joint_speed_rad_s=0.6` (rad/s) for arm execution speed. Change these settings in the shared configuration, not in individual stages. The general `ik_track` API still accepts caller-supplied target sequences; VAMP collision sampling density is configured independently.

For pick/place performance comparisons, report only **perception** and **primary planning** wall time. Run `python3 support/functions/manipulation_phase_times.py ACTION_LOG_DIR ...` from the repository root with the original controller action directories. The report uses ordered phase boundaries; an incomplete interval is null. Execution, protected return, and RPC overhead outside those phases are not included. Raw receipts and safety evidence remain intact.

## Validation

```bash
python -m pytest -c pytest.ini \
  libraries/robot/tests \
  libraries/grasping/tests libraries/sapien/tests libraries/robot_interface/tests -q
```

VAMP, CUDA, and SAPIEN integration tests require the corresponding resources. See the [repository validation entry point](../docs/validation.md) for detailed scope and isolated wheel-installation acceptance.

The cross-package acceptance entry point for installed wheels is [validate_installation.py](tools/validate_installation.py). First install the required shared-library wheels using `pip install --no-deps --target <directory>`, then run:

```bash
python -I libraries/tools/validate_installation.py \
  --site-dir runs/validation/roboeden-wheel-site --repository "$PWD" \
  --output runs/validation/roboeden-wheel-validation/results.json
```

This entry point checks actual import origins, configuration, and all robot meshes outside the source directories, and executes bridge → FK → voxel → point-cloud filtering → collision checks, recording and grasp generation. Resources come from `--repository`, whose native Panda models and network weights must be prepared; JSON and stepwise records are written beside `--output`. It does not install dependencies or compile models.

Package execution, tests, and wheel acceptance depend only on this layer's public interfaces and declared external resources. Upper layers choose cameras, test initial states, and candidate scheduling; motion spacing and speed follow the unified configuration above.
