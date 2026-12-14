---
name: roboeden-add-robot
description: Use when adding a new robot to RoboEden: prepare source models, joint/camera configuration, GraspGenX gripper parameters, sphere URDFs, validated VAMP headers, and user-requested package/simulator integration. Not for routine collision queries, grasp filtering, or IK on existing robots.
---

# Add a New Robot

This skill is the repository-level integration entry point. Locate the repository from this file's resolved path and follow root and target-directory AGENTS.md instructions. First read [configuration fields and coordinate conventions](../../../resources/robots/README.md#1-preparation). Consult the [FR3 configuration](../../../resources/robots/fr3_real/robot_config.json) for a structural example; read its [README](../../../resources/robots/fr3_real/README.md) only when checking FR3-specific resources. Do not copy its joint names, signs, limits, camera poses, or collision exclusions.

Run full generation only for new robots. Existing robots use their validated artifacts directly; for explicitly requested maintenance/rebuilds, follow that robot's README. If dependencies are missing, use the [installation skill](../roboeden_install/SKILL.md) to install what is actually needed, not the entire benchmark merely because a model came from LIBERO.

## Prepare Source Models and Interfaces

Create a separate `resources/robots/<robot_id>/` directory preserving unspherized `robot.urdf`, required `assets/`, provenance/license, and conversion record `provenance.json`. Expand xacro, resolve mesh paths/scales, and preserve actual collision origins, multiple collision elements, inertia, fixed joints, and active joints. Keep robot-specific meshes there. Represent any mounting support required by an unsupported model as an environment obstacle.

Write `robot_config.json`, explicitly specifying root, EEF, gripper root, source files, cameras, GraspGenX configuration, whole-robot/gripper models, and SRDF. Record arm controllable order separately from full simulator joint order including the gripper. Verify mappings among control commands, observations, URDF, and kernels; do not assume identical orders. Map normalized opening commands to actual finger joint values.

Before publishing carried-object planning, configure `attachment_collision.ignore_gripper=true` and the actual `gripper_root_link`. Builds and acceptance must execute the specialized reference's [carried-object collision policy](../../mcps/robot_spheres/skills/robot-spheres-vamp/references/tools.md#carried-object-collision-policy).

`cameras.json` uses original simulator camera names and records intrinsics, parent links, `T_parent_camera`, mounting joint relationships, and initial robot `T_world_base`. World-fixed third-person cameras have parent `world`; runtime positions use the observed base pose and FK. `T_A_B` maps coordinates from B to A; units are metres/radians. Do not confuse OpenCV optical and simulator camera coordinates. Explicitly use an empty list when there are no cameras; never invent calibration.

First check current tool support: fixed base and finite revolute/prismatic limits. Same-type affine URDF mimic dependencies use true reduced Cricket coordinates and explicit full-state expansion; source semantics, observations and simulator tendons must agree. Cycles, missing/type-mismatched dependencies, narrowed source limits, unsupported simulator topology, continuous/floating/planar joints and zero-independent-DOF tools require explicit adaptation; never fabricate joints or limits.

## Generate, Inspect, and Refine Sphere Models

Execute the specialized [robot-spheres-vamp skill](../../mcps/robot_spheres/skills/robot-spheres-vamp/SKILL.md), loading generation, refinement, and publishing references in its current order. Do not maintain another tool-call workflow here.

Integration must deliver whole-robot and independent-gripper models: inscribed grasping parts and enclosing other parts. Check geometry, actual images, workspace, and fresh samples separately. Removed arm geometry cannot provide gripper coverage. A job_id or header's existence is not success; inspect terminal state and validation reports.

Before publishing, create standard `robot_config.json` and register both models. Follow the [configuration specification](../../../resources/robots/README.md#point-cloud-self-filter-compensation) for self-filter compensation fields, limits, and migration checks. Keep final files and rebuild dependencies in the robot directory per [artifact layout](../../../resources/robots/README.md#4-final-layout-and-acceptance); keep intermediate logs in MCP job directories.

## Configure the GraspGenX Gripper

Create `graspgenx/gripper.json` to the robot_configs specification and reference it through `robot_config.json.graspgenx_config`. Include original gripper source, root, source-file hashes, open/close values for all active joints, finger subtrees, derivation method, and `sweep`.

The current parallel-jaw interface uses the gripper root frame, +Z approach, and X opening. `extents_open` / `extents_mid` are full box dimensions; `offset_open` / `offset_mid` are box centers. Also record `fingertip_depth` and `gripper_type`. Derive fully/half-open graspable volumes from original collision geometry, including effective fingers and fingertip pads; do not infer network inputs from inflated sphere models. Verify actual frames, limits, scale, and visualization. Rederive after source geometry changes rather than only updating hashes.

Do not apply the Panda-specific derivation tool to other grippers. If root axes or gripper type are incompatible with the current GraspGenX interface, implement and validate explicit frame/type adaptation rather than relabeling configuration. Grasp API output `T_camera_gripper_root` (first transformed with the capture-time camera world pose) may differ from the arm EEF/TCP; apply the fixed mounting transform before IK.

## Integration and Acceptance

Generated headers do not imply runtime registration. Check current robot_id support in collision, IK, GraspGenerator.generate, and simulator interfaces. If the user requests package use of the new robot, implement native adapters, model selection, joint mappings, EEF/gripper transforms, simulator loading, and camera configuration, then validate them in practice. If only asset preparation is requested, explicitly state that delivery boundary rather than claiming runtime integration.

The specialized publishing workflow builds, validates, and registers native bindings in `robot_config.json.python_bindings`; runtime never compiles. Also verify that whole-robot `controllable_joint_order` and independent gripper joints form a complete nonoverlapping partition. Separately accept `lock_joints` cases for gripper locking, arm-joint subsets, and no locking. See [Robot development](../../../libraries/robot/docs/development.md#3-native-binding-lifecycle) for native capabilities and recovery.

Run in the repository's existing SAPIEN Python environment, with repository-root working directory:

```bash
env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python resources/robots/tools/validate_config.py resources/robots/"${ROBOT_ID:?}" \
  --native --output resources/robots/"${ROBOT_ID:?}"/validation/config_validation.json
```

This checks standard configuration and native kernels, not simulator/application behavior. Additionally verify SAPIEN loading, source/sphere-model FK, camera/base alignment, GraspGenX parameter loading, batched IK-to-VAMP filtering, and return of all valid candidates when too few exist. Extend and test Panda-specific adapters first; changing the configuration ID alone is insufficient.

Integrate carried-object planning with the specialized policy's per-link, whole-robot/gripper, scalar/SIMD, and planning tests. Use the new robot's actual geometry and joints; Panda tests are references only.

Record source files, all artifacts, frame/joint conventions, quality/workspace evidence, limitations, and both rebuild commands in the robot README. Rebuilds must actually pass Cricket generation, C++ compilation, and FK/collision numerical checks. If native adapter inputs change, rebuild bindings per package documentation and validate. `verify_generation.py` is a workflow smoke test for the existing Panda, not acceptance for other robots.

At delivery, list final entry points and validation results. Remove superseded unreferenced candidates, temporary tests, and progress files. Preserve source resources, selected models, official reports, and snapshots/jobs required for rebuilds.
