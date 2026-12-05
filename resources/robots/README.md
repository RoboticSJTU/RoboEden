# Robot Configuration and Integration Specification

See the [installation guide](../../docs/installation.md). The repository includes precompiled Panda whole-robot/gripper modules for matching Linux x86_64 / CPython 3.11 environments; no VAMP rebuild is needed. Build commands here are only for new models, explicit modifications, or incompatible platforms.

The agent workflow for adding robots starts at [roboeden-add-robot](../../support/skills/roboeden_add_robot/SKILL.md).

Each robot has a separate `resources/robots/<robot_id>/` directory. `robot_config.json` is the configuration entry point. Keep source models and final whole-robot/independent-gripper sphere URDFs and VAMP headers at the same directory level. See [fr3_real](fr3_real/README.md) and its [configuration](fr3_real/robot_config.json) for a complete example.

Path conventions: URDF mesh paths are relative to the URDF file. Published JSON `./` and `../` paths are relative to the record's directory. Paths in `graspgenx/gripper.json` are relative to the robot package root per Robot API. Loaders resolve paths at runtime, without developer-machine binding. Existing publications received path-only relocation and corresponding checksum updates: mesh targets, non-path XML, joints, sphere parameters, generated headers, and native binaries were unchanged. This was not respherization or recompilation.

The current example/default robot is `fr3_real`, with calibrated `wrist` and `external` cameras. Reconstructed runs publish their own robot/camera snapshot through Stage 2; do not substitute a legacy camera calibration. The retained `libero_panda` and `reconstructed_scene_gemini335` resources are explicit historical fixtures, not runtime defaults.

`robot-spheres` MCP / `robot-spheres-vamp` skill are for adding robots or explicitly requested collision-model regeneration. Routine collision detection, grasp filtering, IK, and planning use validated artifacts directly. Rebuild scripts apply only to header regeneration with unchanged sphere parameters.

## 1. Preparation

| File / information | Requirement |
|---|---|
| `robot.urdf` | Expanded, unspherized source model retaining actual collision/visual geometry, inertia, link/joint names, axes, limits, and fixed joints. No support stand; represent scene stands as environment obstacles. |
| `assets/` | Referenced meshes/materials and necessary provenance/licenses. Prefer relative paths; `package://` requires explicit package_map. |
| `provenance.json` | Source, version, conversion notes, model/asset hashes. Do not present converted models as manufacturer originals. |
| `robot_config.json` | schema_version=1, robot_id, source_urdf, assets, cameras, provenance, root_link, end_effector, gripper_root_link, models, graspgenx_config, and both joint orders. Follow Panda's field structure. |
| `simulation_collision_meshes` | Optional robot_config.json mapping from existing link names to nonempty lists of package-relative convex mesh paths. Replaces only those links' SAPIEN collisions; vertices are in the original link frame, in metres. Visuals, inertia, joints, SRDF and published planning models are unchanged. Ship and validate the meshes; startup never decomposes geometry. |
| `camera_depth_ranges_m` | Optional camera-name → `[min_m,max_m]` mapping in robot_config.json; optical-axis Z in metres, inclusive endpoints, finite `0 < min < max`. Out-of-range values become 0; unspecified cameras have no range clipping. Distinct from rendering near/far; RGB is unchanged. |
| `cameras.json` | Schema 2, initial `T_world_base`, original camera names, intrinsics, parent_link, and `T_parent_camera`. World-fixed third-person parent is world. Robot-mounted cameras record joint mounting relationships. With no cameras, use an empty list but still provide initial base pose. |
| `robot.srdf` | Reviewed self-collision exclusions. Never infer permanent collision-freedom from finite random samples. Without extra exclusions, use an SRDF containing only the robot root element; builds still exclude fixed-connected components. |
| Gripper information | Independent gripper root, open/closed joint values, original finger geometry, and GraspGenX sweep-volume parameters; see below. |

`T_A_B` maps B coordinates to A; matrices are row-stored 4×4, units metres/radians. `controllable_joint_order` is the arm control order. `simulator_joint_order` is the complete collision-state order of all active joints, including fingers. Map normalized opening commands to finger joint positions separately. Cricket kernels may reorder joints; use the final manifest's `joint_order` index mapping.

Current compilation adapters support fixed bases and finite revolute/prismatic joints, including validated same-type affine mimic dependencies. Native kernels sample only independent coordinates; named full observations are checked and expanded through the preserved coupling. Cycles, incompatible types, narrowed source limits, unsupported simulator topology, continuous/floating/planar joints and zero-independent-DOF tools require additional adapters; never silently rewrite semantics.

## 2. Generate Whole-Robot and Independent-Gripper Models

Follow [robot-spheres-vamp](../../support/mcps/robot_spheres/skills/robot-spheres-vamp/SKILL.md), with parameters from its [tool reference](../../support/mcps/robot_spheres/skills/robot-spheres-vamp/references/tools.md). Use [MCP installation instructions](../../docs/architecture.md) only if the service is missing.

Integration publishes both whole-robot and independent-gripper models, separately certified and built. Recheck gripper coverage after removing the arm. Grasping parts are inscribed; other parts enclose geometry. Do not enlarge grasping spheres to pass enclosure certification. Mixed models check `policy_certified` and retain undercoverage reports. The specialized skill governs fitting and evidence rules.

Panda deterministic fitting uses [fit_panda_grasp_spheres.py](tools/fit_panda_grasp_spheres.py), with geometry validation in [validate_panda_grasp_space.py](tools/validate_panda_grasp_space.py); neither is a generic derivation tool for other robots. Prepare the configuration below before publishing. Intermediate candidates, images, and logs stay in `output/robot_spheres_mcp/`; successful bundles are not modified in place.

## Point-Cloud Self-Filter Compensation

robot-spheres MCP updates `robot_config.json.pointcloud_self_filter` during `publish_robot` and refreshes it after published-header rebuilds. First create standard `robot_config.json` and register `models`.

- `global_extra_margin_m`: robot-wide additional expansion, the maximum compensation across all links of all published models.
- `models.<stem>.link_extra_margin_m`: generated per-link record. Round inscribed-link `max_exposed_gap_m` up to 0.5 mm; enclosing links use zero.
- `models.<stem>.extra_margin_m`: per-model maximum.
- `models.<stem>.spheres_sha256` / `quality_sha256`: hashes of corresponding model and sampled-quality report.
- `quantization_m=0.0005`, `max_extra_margin_m=0.015`: quantization and upper bound. Missing, nonfinite, negative, or over-limit values reject generation rather than silently clipping.

Actual runtime filter-radius expansion is `base margin + global_extra_margin_m`. Motion planning reads its default base margin from `motion_planning.point_radius_m` in `libraries/config.toml`, currently 2 mm; callers may override explicitly. Global compensation affects only observed-cloud robot filtering, not sphere models, VAMP obstacle-point radii, or attachment radii. The global maximum also expands other links' filtering and may remove real environment points touching the robot surface. Original sampling reports are not continuous-coverage proofs.

Migrate existing published models/check configuration:

```bash
python -m robot_spheres_mcp.self_filter resources/robots/<robot_id>
python -m robot_spheres_mcp.self_filter resources/robots/<robot_id> --check
```

These commands use persisted `*_vamp_build/model` snapshots, not deleted historical jobs. Standard `tools/validate_config.py` also checks consistency with publication evidence. After sphere changes, regenerate compensation through publishing rather than manually inheriting old values.

## Native Python Binding Publication

Carried-object collision policy uses `"attachment_collision": {"ignore_gripper": true}`. `gripper_root_link` and all descendants allow attachment contact, including palm, fingers, and tips. Gripper/environment, attachment/environment, and existing attachment checks outside the subtree still run. This setting participates in native-binding build identity; changes require rebuilding bindings. It does not modify ordinary self-collision SRDF, sphere radii, or point-cloud filtering margins. External consumers of generic Cricket headers must apply equivalent rules themselves; production packages use native extensions with this policy applied.

`publish_robot` is a long-running job returning job_id; poll until success before using final artifacts. Before committing files it synchronously compiles, imports, and validates that robot's VAMP native Python bindings, including currently published whole-robot/gripper models and gripper-locking adapters when available. Failure preserves prior releases. Serialize publication for a robot to prevent concurrent whole-robot/gripper configuration overwrites.

`robot_config.json.python_bindings` records actual module directory/name, library hash, build-manifest hash, and optimization level. Bundled Panda `native/linux-x86_64-cp311/` modules are distributed in Git for direct use after cloning in compatible environments. Development caches `vamp_python/<fingerprint>` are not committed. Run `python -m robot_spheres_mcp.python_bindings resources/robots/<robot_id>` only to restore missing development bindings or support an incompatible environment. Reads/planning do not compile automatically; source-header rebuilds refresh bindings. See [Grasping development](../../libraries/grasping/docs/development.md#native-build-and-distribution) for explicit grasp-pose collision-library builds.

## 3. GraspGenX Gripper Parameters

`robot_config.json.graspgenx_config` points to `graspgenx/gripper.json`. `generate_grasps` passes its `sweep` to `GraspGenXSampler.from_sweep_volume` and uses `open` to set independent-gripper collision state.

The JSON must include:

- `schema_version=1`, `robot_id`, `source_urdf`, `root_link`, `source_sha256`: source gripper URDF/mesh traceability. Historical absolute paths resolve against the current identically named robot directory; hashes must still match. Supply external assets separately.
- `open`, `close`: actual-position mappings for every active gripper joint, respecting URDF limits.
- `conventions`: metres; pose `T_world_gripper_root`; +Z approach, X opening; box dimensions are full edge lengths. Other frames require explicit model-input/output transforms, not relabeling.
- `finger_subtrees`, `method`: finger-geometry sources and parameter derivation.
- `sweep.extents_open`, `offset_open`, `extents_mid`, `offset_mid`: full dimensions and centers of inner graspable-space boxes when fully/half open, all in gripper-root coordinates.
- `sweep.gripper_type=0`, `fingertip_depth`: current parallel-jaw integration and fingertip +Z depth relative to root.

Estimate sweep volumes from **original collision geometry**, including full effective finger lengths and fingertip pads. Inflated sphere models must not change the network's geometry description. Inspect fully/half-open dimensions, closed state, and visual overlap; regenerate after source changes. Panda may use `python -m robot_spheres_mcp.gripper_config`; this is Panda-specific. New grippers need derivation from their actual axes, joints, and geometry, not copied Panda signs.

## 4. Final Layout and Acceptance

```text
resources/robots/<robot_id>/
  README.md                     # Provenance, interfaces, limitations, quality, rebuild instructions
  robot_config.json             # Standard entry point
  robot.urdf  robot.srdf         # Whole-robot source geometry and exclusions
  assets/  provenance.json  cameras.json
  source/                       # Original MJCF/xacro etc., if applicable
  graspgenx/gripper.json
  gripper_source.urdf  gripper.srdf
  gripper_attachment.json  gripper_seed_spheres.json
  robot_spheres.urdf  robot_spheres.json
  robot_vamp.hh  robot_vamp.json  robot_rebuild.sh  robot_vamp_build/
  gripper_spheres.urdf  gripper_spheres.json
  gripper_vamp.hh  gripper_vamp.json  gripper_rebuild.sh  gripper_vamp_build/
  preview.png                   # Robot preview rendered in the native scene
```

`*_vamp_build/` contains native validation sources, SRDF, Cricket inputs, compilation commands, joint mappings, build reports, and certified `model/` snapshots. These production snapshots are rebuild dependencies. Publication/rebuild records reference snapshots, not temporary output jobs. After repository migration, offline validation/rebuild uses the current robot directory and VAMP sources without rewriting original certification files/hashes. Headers copied into VAMP's source tree and `collision_check` executables are rebuildable local artifacts, not required Git distributions.

Run from repository root:

```bash
source support/functions/activate.sh
env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python resources/robots/tools/validate_config.py resources/robots/fr3_real \
  --native --output runs/validation/roboeden-fr3-validation.json
# In isolation: recertify current Panda sphere seed → Cricket → VAMP, publish, and rebuild gripper:
env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python resources/robots/tools/verify_generation.py
```

The second command smoke-tests recertification/compilation/publication of the current Panda sphere seed (link7 is a visual-derived open mesh, without Foam preprocessing), not replacement of refined production models. On success it removes its temporary models/jobs and retains a summary; on failure it preserves state. Standard checks cover paths, model hashes, joint/camera configuration, gripper parameters, and published certified artifacts. `--native` loads configured native bindings and compares each model against independent FK/collision references on 32 fresh states, without relying on local `collision_check` executables. Finite sampling and floating-point surface certification do not prove no missed collisions in continuous space; retain task-scene workspace reports and cross-sections for quality evaluation.

Rebuild commands are `bash resources/robots/<robot_id>/robot_rebuild.sh` and `gripper_rebuild.sh`; they regenerate, compile, validate, then update final headers. Sphere-model changes require refinement / build / publish, not editing final URDF and rebuilding alone.

**Generated files do not automatically adapt every package.** RobotRegistry discovers production models/bindings from profiles. Grasp generation also requires supported gripper layouts, finger-pad collision names, camera configuration, and precompiled pose-collision libraries. SAPIEN bridge has separate loading configuration. Verify frames, joints, cameras, and native model mappings for new robots, then run relevant package tests. See [Robot development](../../libraries/robot/docs/development.md) and [Grasping](../../libraries/grasping/README.md).

## Active project robot

The repository-root [robot.toml](../../robot.toml) selects one `robot_config.json`. Change only that pointer to choose another onboarded package. Do not copy robot ID, joint metadata or camera parameters into stage templates; they resolve the selected profile. Run-local snapshots and explicit source-model tests retain their own identities for reproducibility.
