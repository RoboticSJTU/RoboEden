# FR3 v2.1 calibrated robot

## Optical calibration update (2026-11-16)

The active wrist/external optical mounts and board reference now use the supplied
40-pose calibration; see [source and integration notes](calibration/2026-11-16/README.md).
The source bytes, provenance hash and explicit unverified absolute-accuracy status
are preserved. Maintained simulation camera deployments are re-expressed from the
updated rig using each deployment's base pose. Existing run observations, plans,
previews and earlier acceptance records remain historical evidence, not validation
of the new calibration. Start a fresh capture and replan; do not resume old motion
with updated extrinsics. No hardware command was sent during this synchronization.


Entry point: `robot_config.json`. Robot ID: `fr3_real`. This is an independent configuration, not a Panda profile or a hardware driver.

## Source and approved scope

The user supplied `RoboEden_FR3_Calibration_2026-11-11.zip`. `provenance.json` binds the archive digest; `source/export_manifest.json` records its original robot-package file hashes. Original source URDF and manufacturer meshes are retained, with the Franka description Apache-2.0 license in `licenses/`. Complete original controller/calibration evidence remains in the task-local import and original user archive; historical machine paths are not runtime configuration.

By explicit user choice, collision geometry includes only the supplied robot, hand and fingers: no camera body, printed camera mount or cabling geometry. The two calibrated cameras are still present. Opening uses the nominal URDF range, not measured/homed endpoints. No robot connection or physical motion was performed; hardware execution remains disabled. This package is a nominal source-model simulation/planning configuration, not a real-hardware safety certification.

## Frames, joints and cameras

- `T_A_B` maps B coordinates into A; metres/radians, row-stored 4x4 transforms.
- Source dummy root `base` and physical base `fr3v2_1_link0` are joined by identity. `world` is chosen equal to that physical base, not independently surveyed.
- Arm EEF/TCP is `fr3v2_1_hand_tcp`; hand body is `fr3v2_1_hand`.
- The explicit fixed frame `fr3v2_1_grasp` maps source hand Y opening into GraspGenX root X opening and retains +Z approach. All original link poses and geometry are unchanged; existing fingertip boxes receive stable collision names only. `frame_adapter.json` records the source, transform and independent comparison.
- Seven arm joints and both finger joints form nine independent whole-robot kernel coordinates; the independent gripper kernel has two. Runtime URDF mimic tags were removed at the user request. The original archive URDF retains its source mimic tag unchanged. Physical observations preserve both finger positions independently.
- `MotionPlanning.configuration` accepts complete consistent named physical observations or independent kernel states. Batch arrays/plans use published kernel order. `expand_trajectory` expands every waypoint to physical order. No equality constraint is applied between the two physical finger observations; unequal contact states are accepted without projection or averaging. Normalized opening is 0 closed/1 open, mapping each nominal finger position from 0 to 0.04 m.
- Normalized opening still drives both fingers toward their nominal symmetric endpoints. Public observations retain both measured finger positions. Gripper planning metadata distinguishes `planning_gripper_joint_names` from physical `gripper_joint_names`.
- `wrist` is attached to the actual hand using `T_hand_camera = T_hand_tcp @ T_tcp_camera` from the preserved calibration. `external` is world-fixed. Original serials, K and calibrated optical poses are retained. Optical axes are +X right/+Y down/+Z forward, optical-Z depth is metres, zero denotes unknown, and pixel-center offset is 0.
- `raw_camera_parameters.json` preserves distorted native calibration. Only rectified RGB and registered optical-Z depth may use `cameras.json`; the inspected read-only `tools/rgbd_adapter.py` performs conversion. It does not acquire frames or synchronize devices.

Calibration is an engineering baseline, not submillimetre absolute accuracy: original internal-consistency and absolute-accuracy flags are false. Moving-wrist acquisition requires independently validated exposure/state association. Recheck extrinsics after remounting/movement and active profiles after device/profile changes.

### Calibration-to-simulation world frames

The exported calibration chooses `world == fr3v2_1_link0`. The planning URDF's
dummy `base` is an identity alias of link0, not a table/floor frame. `T_A_B` maps
points from B to A with column vectors; do not invert or transpose the exported
optical pose. In the source calibration, the external optical centre is
`[0.0279429501, -0.4596529104, 0.7049055627]` metres relative to the physical base.

A simulation scene generally uses a different world, with the robot raised to
its table and possibly translated/rotated. When transplanting the calibrated
robot/camera rig into that scene, explicitly re-express each world-fixed camera:

```text
T_scene_camera = T_scene_base @ inv(T_source_base) @ T_source_camera
T_scene_wrist(q) = T_scene_base @ T_base_hand(q) @ T_hand_camera
```

Here the two base transforms come from the destination/source camera files'
`initial_robot_base_pose_world`. Keep the link-mounted wrist extrinsics unchanged:
they already include `T_hand_tcp @ T_tcp_camera`. Keep calibrated intrinsics and
the OpenCV optical axes (+X right, +Y down, +Z forward) unchanged as well.

`parent_link="world"` still means **fixed in the destination world** at runtime.
Neither the robot reader nor the simulator should automatically multiply that
pose by the current base pose. Re-expression is a deployment operation, not a
rule that makes a fixed camera follow robot motion. If the robot alone physically
moves relative to an independently surveyed camera, retain that camera's actual
world pose instead of transplanting the rig.

For example, `plates_blocks` has `T_scene_base` translation `[-0.66, 0, 0.912]` m.
Its correct external world position is `[-0.6320570499, -0.4596529104, 1.6169055627]`
m, preserving the source camera-to-base geometry. Copying the source world matrix
unchanged instead puts the optical centre 0.207 m **below** the simulated base.
All seven source-scene presets and the storage-package alias now use the explicit
re-expression. Source `cameras.json`, `transforms.json`, raw calibration, and
base-identity presets are unchanged. Auxiliary review viewpoints are unaffected.
Existing run snapshots are immutable: start a new host/run with the corrected
scene camera file; restarting with an old copied robot package retains the bug.

Regression checks (from repository root in the activated environment):

```bash
python -m pytest tests/test_robot_defaults.py tests/test_camera_frame_binding.py -q
```

## Collision policy and evidence

Palm and both complete finger links use contained spheres with a positive inset. Arm links use enclosing surface-certified spheres. Whole model: 245 balls; standalone gripper: 117. Each inner ball lies inside one original collision solid; this preserves grasp clearance but deliberately under-approximates contacts. `policy_certified=true` is not whole-solid `certified=true` and not a continuous-path safety proof.

Fresh whole-model checks used 340,000 source-surface samples with zero observed outer misses. Source collision `link7.stl` is non-watertight, so whole-model solid checking is incomplete. Workspace validation alone uses an explicitly documented convex hull enclosure for that open source mesh; source geometry is not repaired or replaced. Reports retain intentional inner false negatives, never crediting them as workspace recovery.

Paired 8,192-state holdout: table sampled position-workspace loss was 2.85% for the selected mixed model versus 3.01% for an enclosing-gripper baseline. Ten inner-model unsafe accepts remain in that fixture. This is a static conservative-surrogate comparison, not arbitrary-scene or continuous reachability proof.

Whole-robot and standalone-gripper clearance checks each covered 1,242 original-geometry box probes across open/half/closed states, lateral offsets and insertion depths. Of 450 source-free cases, selected spheres falsely rejected zero, versus 230 for the enclosing baseline. Twelve intentional inner-approximation unsafe accepts were retained in each scope. Neighboring outer wrist balls did not reduce clearance in this bounded fixture; this does not establish exact contact boundaries for every object.

SRDF retains reviewed fixed-assembly and directly adjacent-joint exclusions only, matching the actual build. Carried-object contact ignores the gripper subtree only; gripper/environment, arm/attachment and attachment/environment collisions remain active. Self-filter reserve compensates sampled inner-shell gaps only and does not enlarge planning spheres.

## Previous coupled-model acceptance

The earlier coupled-model repository regression passed 728 tests with 6 skipped. The robot-specific runtime tool validated 33 fresh states, all three locking modes, full physical trajectory expansion, both original camera calibrations, attachment policy, carried-object planning and a 7-step production `RobotSession` execution in SAPIEN. Public RGB-D grasp generation returned 6 external and 2 wrist candidates in a controlled cube fixture; actual network inference returned 4 raw proposals. Composing the 8 screened camera-frame grasps through the exact fixed grasp-root-to-TCP transform produced 51 self-collision-valid IK attempts out of 128, not an executed grasp or complete environment/path acceptance. The original controller-exported 27 TCP/wrist reference poses agree to 3.33e-16 maximum matrix-element difference. Those previous results describe the old coupled model and do not certify the independent-finger migration. Current `acceptance.json` binds the new artifacts and current validation.

## Regeneration and acceptance

Activate the maintained environment from the repository root. Ordinary runtime loading never compiles.

```bash
source support/functions/activate.sh
python resources/robots/tools/validate_config.py resources/robots/fr3_real --native --output runs/validation/fr3-config.json
python resources/robots/fr3_real/tools/validate_runtime.py --output runs/validation/fr3-runtime
```

Header rebuilds preserve the selected sphere models and mixed policy:

```bash
bash resources/robots/fr3_real/robot_rebuild.sh
bash resources/robots/fr3_real/gripper_rebuild.sh
python -m roboeden_grasping.build --robot-configs resources/robots --robot-id fr3_real
```

Geometry/sphere changes require the complete add-robot generation/refinement/publication workflow, not merely a header rebuild. Production model snapshots, source geometry, SRDF, source hashes and joint mappings are rebuild dependencies. `validation/` contains local acceptance evidence; original task artifacts retain generation, clearance and paired-workspace records.

## Simulation initial-view presets

`robot_config.json.simulation_collision_meshes` replaces only `fr3v2_1_link5` in SAPIEN with 13 source-derived convex pieces. The default single-hull import fills the wrist recess and falsely blocks some camera poses. See [piece provenance and regeneration](assets/simulation/link5/README.md). Original URDF, kinematics, inertia, SRDF, gripper geometry and planning spheres are unchanged; no collision pair is disabled. The bundled standalone bridge fixture ships the same configuration and meshes. Existing running hosts retain their loaded model; start a new run to apply this setting. This is a simulator geometry correction, not hardware collision calibration.

The seven private source scenes share `simulation_human/config/fr3_initial_joints.json` (repository-root-relative). Scene deployment camera files preserve the calibrated optics and camera mounts while retaining their existing simulation base placements. The public `variants/default_scene/cameras.json` preset uses the same joints for the retained reconstructed example in robot-base coordinates. Neither variant changes this package's source `cameras.json` calibration or fixed external-camera transform. Initial visibility is not a task-success or hardware-motion claim.

At the user request, both `wrist` and `external` use the previous Orbbec Gemini 335 observation-distance policy: inclusive optical Z from 0.26 to 3.0 m, declared in `robot_config.json` as `camera_depth_ranges_m`. The current runtime observation margin is 0.10 m at each end, giving a preferred view-planning interval of 0.36 to 2.90 m. The existing simulator sensor model sets depth outside 0.26–3.0 m to unknown (zero); the view-pose margin is not an additional image filter. Action skills do not additionally clip received depth images. Calibrated intrinsics, extrinsics and initial poses are unchanged. This is a reused deployment policy, not a newly measured hardware-range certification.

## Independent-finger migration

At the user request, only the runtime coupling was removed, aligning observation/planning treatment with the legacy Panda interface. Meshes, collision sphere centers/radii, limits, nominal endpoints and camera mounts are unchanged. Both whole-robot and standalone-gripper models were regenerated and compiled for their new 9/2-coordinate kernels. Fresh validation covered 33 independent states, asymmetric finger observations, three planning lock modes, attachment checks and a 7-step SAPIEN execution. Self-filter reserves were resampled for independent fingers using the canonical derived-profile generator; planning spheres are unchanged. The source archive and prior task evidence remain untouched; no real-hardware coupling or driver behavior is inferred from this simulator adaptation.
