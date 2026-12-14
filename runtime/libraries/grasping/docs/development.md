# Grasping Development and Maintenance

Applies to `roboeden-grasping` 0.2.2. See the [README](../README.md) for usage, the [API](api.md) for public contracts, and the [Algorithm Guide](algorithm.md) for details.

Navigation: [Resources](#environment-and-external-resources) · [Native build](#native-build-and-distribution) · [Configuration](#configuration) · [Source](#implementation-entry-points) · [Tests](#tests-and-build-checks).

## Environment and External Resources

Requires Linux x86_64, AVX2/FMA, a CUDA GPU, PyTorch 2.7.1, PyTorch Kinematics 0.10.0, and a published standalone gripper configuration.
Voxelization, FK, and contact scoring use CUDA; neighbor searches and support fitting use NumPy/SciPy on CPU. Depth geometry uses native batched CPU computation (at most two worker threads for large batches), and closing collision queries use VAMP CPU SIMD.
No CPU generation fallback exists. Plotly provides interactive 3D visualization.

See the [Installation Guide](../../../../docs/installation.md); [pyproject.toml](../pyproject.toml) is authoritative for dependencies. The fallback network's `network` extra declares `graspgenx==1.0.0`. First install that dependency and its runtime dependencies from the repository-pinned `runtime/third_party/GraspGenX`; do not substitute an arbitrary same-named distribution. Runtime also requires:

- Gripper source URDF, meshes, sphere models, VAMP release manifest, precompiled Python bindings, and `grasping_native` in `runtime/resources/robots/<robot_id>/`.
- Camera configuration referenced by the profile's `cameras`; only the named camera's intrinsics are read. The full robot URDF is not loaded and configured reference poses are unused.
- When geometric candidates are empty: local [GraspGenX](https://github.com/NVlabs/GraspGenX/tree/b9429097728cb1c430dd78b92edf17ba318aad03) checkout, inference dependencies, downloaded `runtime/resources/models/graspgenx/release/{gen,dis}` weights, and this gripper's sweep description.

Importing starts no CUDA, download, or build. Generator construction initializes gripper CUDA FK and loads precompiled collision libraries. GraspGenX loads on first need for fallback candidates and is then reused.
Missing/corrupt resources raise errors without automatic downloads or disguising backend errors as empty results. Upstream loading may log messages; this configuration uses PTV3, so warnings about missing unused PointNet++ extensions do not affect inference.

## Native Build and Distribution

The repository includes precompiled FR3 models matching Linux x86_64 / CPython 3.11. This command is only for explicit rebuilds, new models, or incompatible platforms, not routine operation:

```bash
python -m roboeden_grasping.build  # Uses the project runtime/robot.toml selection.
```

Outputs are `grasping_native/posed_collision.so` and `build.json` under the matching configuration directory. Building requires a C++17 compiler and repository VAMP source.
Runtime verifies source/binary hashes without recompiling. See the [Robot Development Guide](../../robot/docs/development.md) for robot Python-binding release requirements.
Wheels contain Python implementation, default configuration, and collision-adapter source, but not model weights, robot configurations, or precompiled models. Supply these resource paths explicitly after deployment.

## Configuration

[Shared TOML](../../config.toml) uses `schema_version=1`. Algorithm configuration is read on each generation call; update files atomically and do not modify them during generation. See [Shared Configuration](../../README.md) for in-process/persistent-service activation behavior.

| Table | Key items and current defaults |
|---|---|
| pointcloud | `voxel_radius_m=.005`, voxel circumsphere radius |
| motion_planning | `point_radius_m=.002`, VAMP obstacle-point sphere radius; independent of voxel radius |
| grasping | `max_candidates=3072`, `max_anchors=192`, `max_surface_points=8000`, `roll_samples=8` |
| grasping | `max_view_approach_angle_deg=75`, maximum angle between candidate approach and camera-to-contact-center direction |
| grasping | `surface_spacing_m=.002`, `contact_tolerance_m=.002`, `edge_margin_m=.001`, `clearance_m=.0003` |
| grasping | `depth_relaxation_m=0.0`, retreat range along approach axis |
| grasping | `approach_m=.08`, `collision_spacing_m=.005`, independent approach-validation sampling settings |
| grasping | `friction_coefficient=.5`, `outline_depth_m=.008` |
| grasping | `min_contact_area_m2=.000016`, `robustness_translation_m=.001`, `normal_margin_deg=2`, internal surface-contact adaptation |
| grasping_contact | `tip_only_cells=1`, `shallow_halfpads=.75`, `weak_contact_penalty=.25`; optional table with defaults |
| grasping_network | `proposal_count=3072`, `proposal_chunk=256` |
| grasping_support | `search_radius_m=.04`, `exclusion_margin_m=.004`, `distance_tolerance_m=.003` |
| grasping_support | `max_tilt_deg=20`, `min_points=30`, `min_sectors=3` (8 angular sectors, at least 3 points each) |
| grasping_support | `max_samples=4096`, `hypothesis_count=128` |

Internal local-lift settings: `max_local_lift_m=.03`, `local_lift_pose_chunk=64`, `local_lift_point_chunk=2048`, `local_lift_max_iterations=64`, `local_lift_epsilon_m=.00001`. Generation/ranking does not call that tool.

All non-legacy fields in grasping, grasping_network and grasping_support are required. These tables and grasping_contact reject unknown keys. Older grasping.balance_weight values in [0,1) are parsed but do not affect ranking.
Count/chunk/iteration parameters are positive integers; `depth_relaxation_m` is finite and nonnegative; other grasping reals are finite and positive. Maximum view angle ∈(0,90]. Both contact depth settings are in (0,2]; the soft penalty weight is in [0,1].
VAMP radius is finite and nonnegative. Support search radius exceeds boundary-exclusion distance; tilt ∈(0,90), min_points ∈[3,max_samples], min_sectors ∈[1,8].
Robot sphere radii, gripper open/close settings, and self-filter global compensation come from published models. Model changes require republishing and reconstructing instances.

## Implementation Entry Points

- [api.py](../src/roboeden_grasping/api.py): standalone gripper assembly, RGB-D/filter pipeline, geometry/backing-plane free-space/GraspGenX fallback order, and frame transforms.
- [calibration.py](../src/roboeden_grasping/calibration.py), [support.py](../src/roboeden_grasping/support.py): intrinsic calibration loading and local support estimation.
- [generator.py](../src/roboeden_grasping/generator.py), [proposals.py](../src/roboeden_grasping/proposals.py), [height_field.py](../src/roboeden_grasping/height_field.py): geometry, contact, observed height field, center-of-mass proxy, and candidate scoring.
- [depth_geometry.py](../src/roboeden_grasping/depth_geometry.py): U-shaped three-segment outline from existing sweep configuration without source-model dependencies.
- [pose_clearance.py](../src/roboeden_grasping/pose_clearance.py): batched CUDA candidate-pose clearance correction; [gripper.py](../src/roboeden_grasping/gripper.py): actual finger-pad and sphere-model adaptation.
- [free_space_probe.py](../src/roboeden_grasping/free_space_probe.py): arbitrary-orientation local backing-plane fitting and depth-ray evidence for opposing-contact hypotheses.
- [collision.py](../src/roboeden_grasping/collision.py), [native/posed_collision.cpp](../src/roboeden_grasping/native/posed_collision.cpp): CAPT lifecycle and native VAMP SIMD queries.
- [network.py](../src/roboeden_grasping/network.py): lazy GraspGenX loading and chunked inference; [visualization.py](../src/roboeden_grasping/visualization.py): display all candidates.

VAMP provides collision queries. Candidate generation, support estimation, local contact scoring, and pipeline composition are this package's implementation, not native VAMP capabilities.

## Tests and Build Checks

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest runtime/libraries/grasping/tests runtime/libraries/robot/tests/test_pointcloud_config.py -q
python -m pip wheel --no-deps --no-build-isolation runtime/libraries/grasping -w runs/validation/grasping-dist
```

Maintained tests use analytical scenes, real native backends, and package RGB-D fixtures without importing experiments.
Real GraspGenX integration for the all-candidate branch is skipped by default and must be explicitly enabled. Source/weights default to the repository install layout; prepared external directories may also be specified:

```bash
ROBOEDEN_TEST_GRASPGENX=1 \
ROBOEDEN_GRASPGENX_SOURCE="$PWD/runtime/third_party/GraspGenX" \
ROBOEDEN_GRASPGENX_CHECKPOINTS="$PWD/runtime/resources/models/graspgenx" \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest \
  runtime/libraries/grasping/tests/test_api.py::test_all_proposals_reuse_branch_certificates -q
```

When enabled, missing resources fail explicitly without automatic download. This checks branch merging and evidence reuse, not physical grasp acceptance.
[test_api.py](../tests/test_api.py) covers fallback order on actual drawer observations and public calls/candidate metadata with horizontal/tilted backing planes. Rotated scenes in the latter use an empty primary-branch result to trigger the real fallback and isolate its integration; rotated-gravity scenes are not physical grasp-success experiments.
Coordinate frames, support estimation, and score correspondence across three asset types are maintained by `tests/test_api.py::test_estimated_support_camera_results_preserve_frame_and_scores`; installed-package acceptance uses the [cross-package acceptance entry point](../../README.md).
Long-term RGB-D / mask regression inputs are in `tests/fixtures/`. Maintained tests above check interfaces, optional support-plane behavior, and free-space fallback; `GraspGenerator.visualize()` generates candidate visualizations from the current round's inputs.

Maintained depth-geometry regressions use [test_depth.py](../tests/test_depth.py) and package fixtures, without experiment directories or machine-local historical outputs.

Tests do not require the entire approach path of every raw candidate to be collision-free. Collision primitives are still compared with independent geometry. Action skills select, plan, and check executable paths against current scene observations; offline candidate tests do not replace that process.
