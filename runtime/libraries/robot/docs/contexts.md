# Explicit contexts and control targets

## Observation

`robot.capture_context(observation, *, observation_id='', reference_joints=None) -> ObservationContext` reuses the published observation-to-RGB-D/FK interface. It returns an owned read-only snapshot containing `joints`, `configuration`, `T_world_root`, `T_root_eef`, camera-name-indexed `images`, and `observation_id`. Joints and geometry correspond to raw measurements; configuration also contains a valid planning reference. Later captures do not overwrite earlier snapshots. Construction boundaries are validated once; use checks owner identity without repeatedly hashing images. Read-only arrays are a usage contract, not process-safe isolation.

`robot.mask_to_attachment(mask, camera_name, *, context=None, ...existing geometry parameters)` can explicitly select a snapshot; None uses the latest successful observation. `robot.masks_to_attachment(masks_by_camera, *, context=None, **options)` transforms envelopes of the same target from multiple views into EEF coordinates and merges them without clipping or shrinking radii. Higher layers own target association and observation timing. Failure preserves the previous attachment; clear it with `robot.clear_attachment()`.

`merge_attachments(parts)` performs the same purely geometric merge. Each input has spheres `(N,4)` and `T_eef_object (4,4)`; the result uses the native planning schema, with no identity inference. At least one nonempty part, finite spheres, and positive radii are required; invalid arguments raise ValueError.

## Planning

`mp.prepare_context(*, updatable_pointcloud=False, **geometry) -> PlanningContext` reuses native CollisionContext. Geometry arguments match environment construction: pointcloud, point_radius, spheres, attachment, query_radius_range, config_path. Coordinates are in the robot root frame. Input clouds must be filtered using acquisition-time measured joints. Payload point clouds still require query_radius_range covering robot and payload sphere radii. Point clouds are static by default; `updatable_pointcloud=True` creates one CAPT supporting batch point additions/deletions and requires pointcloud, allowing an empty `(0,3)` array.

`mp.ik`, `mp.ik_track`, `mp.validate`, `mp.validate_motions`, and `mp.plan_trajectory` accept `context=ctx`, mutually exclusive with geometry arguments. A context belongs to its creating mp instance; wrong ownership or mixed geometry raises ValueError. `plan_trajectory` may omit filtered_pointcloud with a context; config_path still controls postprocessing sampling. Callers maintain scene freshness and create a new context when static point clouds, attachment, point-sphere radius, or query-radius range changes. Omitting attachment creates a robot/environment-only context and does not read Robot's saved attachment.

### Batch point-cloud updates

`mp.update_pointcloud(context, *, remove_ids=(), add_points=None) -> PointcloudUpdateResult` applies an entire deletion/addition batch in place. Only contexts created with `updatable_pointcloud=True` are accepted. Planning, queries, and updates on the same mp are serialized by a shared lock; never bypass it for concurrent native-context operations. Independently created contexts retain their own geometry.

| Parameter | Type / default | Contract |
|---|---|---|
| context | PlanningContext, required | Must belong to the current mp and contain one updatable CAPT |
| remove_ids | 1D integer array, default `()` | Initial point IDs are input row numbers `0..N-1`; only currently active IDs are accepted. Negative, boolean, floating, duplicate, and deleted IDs are forbidden |
| add_points | Finite `(M,3)` ArrayLike, default None | Converted to float32, model-root coordinates in m; None adds nothing; empty arrays must be `(0,3)`; duplicate coordinates remain distinct points |

New IDs follow add_points row order, increase monotonically, and are never reused. Save returned IDs for later deletion; deleting points does not renumber others. One batch can delete old points and add new ones. Ordinary leaves directly batch-update candidate IDs; deletion traversal shares processed-subtree markers. Only leaves whose representatives become invalid recover their complete candidate sets and recheck pruning conditions. SIMD data is packed once per changed leaf; split axes, thresholds, and tree depth remain unchanged, and CollisionContext is not recreated. Invalid inputs, ownership, or static contexts raise ValueError before mutation; nonboolean updatable_pointcloud raises TypeError. Lower-level failures such as memory exhaustion may propagate; discard the context if they occur.

The returned `PointcloudUpdateResult` is a frozen dataclass. `added_ids` is an independent read-only int64 array. `removed_count`, `affected_leaves`, and `active_points` count deletions in this batch, actually repacked leaves, and active points after the update. `recovered_leaves` counts leaves whose invalid representatives caused full candidate recovery, a subset of affected_leaves. `native_nanoseconds` includes native ID/point validation, affected-region location, and leaf updates, excluding Python input conversion. `total_nanoseconds` starts at Python method entry and includes validation, lock waiting, binding conversion, and native execution. Without additions/deletions, leaf statistics and native_nanoseconds are all 0. All timing units are ns.

```python
import numpy as np
from roboeden_robot import RobotRegistry

mp = RobotRegistry('runtime/resources/robots').robot().motion_planning
ctx = mp.prepare_context(pointcloud=np.empty((0, 3)), updatable_pointcloud=True)
first = mp.update_pointcloud(ctx, add_points=[[1, 0, .1], [1, .1, .1]])
second = mp.update_pointcloud(ctx, remove_ids=first.added_ids[:1],
                             add_points=[[1.02, 0, .1]])
q = mp.configuration(mp.limits.mean(axis=1))
print(second.added_ids, second.active_points, mp.validate(q, context=ctx))
```

Collision-radius ranges are fixed at creation. Updates do not refilter robot/payload points or update attachment; callers must filter added points using the correct observation. Deletion is exact by ID, not inferred from coordinates or nearest neighbors. Allocated-ID metadata and reusable SIMD buffers are retained; long-running use does not automatically compact IDs or rebalance the split tree. Update regions expand conservatively by maximum query radius; large scattered batches may affect most leaves, so cost depends on more than point count. Buffer growth may move existing memory but does not rebuild the split tree.

Initialize the split tree with a complete first-frame cloud when possible. An initially empty cloud has one leaf, and adding many points retains that single leaf, potentially degrading queries to full scans. Distribution changes from extensive additions/deletions can also reduce query efficiency.

[`mp.validate_motions`](api.md#motionplanningvalidate_motions) reuses a required context to batch-check native discrete motions between `(B,D)` starts/goals. Starts are batch-checked by default; `check_starts=False` is only for complete call chains that already covered every start, avoiding duplicate checks.

[`mp.validate_observed_motion`](api.md#motionplanningvalidate_observed_motion) connects a measured start to a valid goal, allowing finite out-of-bounds starts and checking collision at both ends. Callers remain responsible for recovery execution, velocity constraints, and post-execution observation.

Up to four solvers are cached by limits and solver_options. Each solve refreshes initial seeds/retry counts, and native solve clears iteration state. Successful IK results are not cached and collision precision is unchanged.

`mp.filter_self_from_pointcloud(..., return_indices=True)` returns int64 input-row indices, retaining duplicate rows in order; by default it still returns points. Indices are recovered as an exact ordered subsequence of native filtering output, not guessed by nearest neighbors.

### Voxel-driven incremental contexts

See the [Robot VAMP lifecycle](robot-api.md#robotprepare_vamp_environment) for Robot-managed base environments and payload derivation. The methods below are explicit local-update interfaces in the base package and do not automatically read Robot caches.

```text
mp.prepare_voxel_context(voxels, *, T_root_world=None, point_radius=None,
    spheres=None, attachment=None, query_radius_range=None, config_path=None) -> PlanningContext
mp.update_voxel_context(context, voxels) -> VoxelUpdateResult
```

`voxels` is a `roboeden_pointcloud.VoxelGrid` already filtered using acquisition-time measured joints and payload geometry. After obtaining the complete root-frame cloud with `to_pointcloud`, map body-filter row indices back to voxels with `voxels.select(keep_indices)`. Initialization converts these voxels to points and creates an updatable CAPT, while storing an independent voxel snapshot and voxel-to-CAPT-ID mapping on the GPU.

`T_root_world` is a finite rigid `(4,4)` fixed world-to-model-root transform. None means identity, so voxel-world and model-root coordinates coincide. Other geometry parameters and exceptions match prepare_context. Updates require the same origin, voxel resolution, world frame, and fixed root transform. Create a new context if transform, point radius, or query-radius range changes; attachment can be replaced within the range using fork_context below. Native bindings load only once per process; restart after replacing binaries.

Updates batch-compute integer-key differences on the GPU: retained cells inherit CAPT IDs; deleted cells download IDs only; only added cells convert centers and download XYZ. Color/pixel-count changes do not update CAPT. Mappings and full key sets stay on the GPU, without per-point Python dictionaries or floating nearest-neighbor matching. CPU geometry transfer is 8 bytes per deleted ID and 12 bytes per added XYZ, plus six grid-bound scalars. Snapshot and mapping costs also count toward total time.

`VoxelUpdateResult` is a frozen dataclass: `point_update` is the PointcloudUpdateResult above; `difference_nanoseconds` measures synchronized GPU differences; `pointcloud_nanoseconds` includes incremental indexing, center calculation/transforms, and ID/XYZ host copies; `mapping_nanoseconds` covers new-ID upload and GPU mapping maintenance; `total_nanoseconds` starts at entry and additionally includes snapshots, validation, lock waiting, and Python work; `algorithm` identifies the difference algorithm. All units are ns; incremental conversion is not pure transfer time.

Only voxel contexts owned by the same mp are accepted. Invalid owner/type/metadata fails before mutation. Low-level update_pointcloud is forbidden on these contexts to avoid ID-map mismatch. `context.voxel_grid` is the current owned GPU snapshot, accessed under a read-only contract; later input changes do not alter it. Concurrency and memory-failure contracts match batch point-cloud updates.

Self-contained synthetic two-frame example, with no robot motion:

```python
import numpy as np
from roboeden_pointcloud import RGBDImage, voxelize, to_pointcloud
from roboeden_robot import RobotRegistry

mp = RobotRegistry('runtime/resources/robots').robot().motion_planning
measured = mp.configuration(mp.limits.mean(axis=1))
rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
depth = np.ones((16, 16), dtype=np.float32)
K = np.array([[100., 0, 8], [0, 100., 8], [0, 0, 1.]])
def frame_grid(x):
    T = np.eye(4); T[0, 3] = x
    grid = voxelize([RGBDImage(rgb, depth, K, T)])
    rows = mp.filter_self_from_pointcloud(to_pointcloud(grid), measured, return_indices=True)
    return grid.select(rows)

ctx = mp.prepare_voxel_context(frame_grid(0))
result = mp.update_voxel_context(ctx, frame_grid(.01))
print(result.point_update.removed_count, len(result.point_update.added_ids), result.algorithm)
```

Process real observations using each frame's measured joints and consistent calibration. The input grid is the complete accepted occupancy set; missing cells are deleted. For partial observations, callers must first maintain an occupancy policy for unknown/occluded regions. Reuse the same filtered result within a stage; never repeatedly crop for candidate IK states.

### Independent derived contexts

`mp.fork_context(context, *, attachment=None) -> PlanningContext` deep-copies the native environment and voxel-to-point-ID mapping, retaining CAPT splits, candidates, and active point IDs without tree construction. Input must belong to the same mp. The result supports independent queries/local updates; modifying either side leaves the other unchanged. Attachment uses the existing sphere/transform schema; None clears it while retaining other obstacles and points. Attachment sphere radii must fall within the source CAPT query-radius range, otherwise ValueError is raised without changing the source. Prepare the base environment with an explicitly wider range when needed.

Copying allocates CPU/GPU buffers and consumes memory/time proportional to environment size; this is not zero-cost sharing. It filters no points automatically: apply filtered voxel subsets to the derived context using update_voxel_context. Fork, updates, and queries share the same mp lock. If the loaded binding lacks fork, rebuild it and restart the process first.

## Commands

`CommandState.from_feedback(info)` accepts `StepResult.extras` from a successful bridge step and reads `arm_target`, `gripper_target`, and `command_id`; missing fields raise KeyError. Commands are not inferred from measured fingers. `state.command(gripper=None)` returns an independent `[arm..., gripper]` NumPy vector. None retains the accepted opening; an explicit `[0,1]` value supplies a new target. Submit it through the existing JointPositionCommand.

`CommandState(arm_target, gripper_target, command_id)` validates a finite nonempty arm vector, normalized gripper target, and nonnegative integer ID; it does not claim the target was reached or robot joint limits were checked. The published bridge still validates and executes commands. Geometry always uses measured joints.

Distinguish tolerances for numeric representation, perception/control, and task/safety. Callers select values appropriate to precision, units, and purpose; nanometre-level finger symmetry is not an action-completion condition.

Observation entry points accept finite out-of-bounds measurements. `reference_joints` can specify a complete valid planning reference when bounds are exceeded; omission uses boundary projection. Camera/EEF, attachment, and current self-filtering use raw measured geometry, while planning reads `context.configuration.configuration`. A reference configuration must not be treated as an already-reached robot state.

Contact-only kinematics is available through [`mp.ik_kinematics`](api.md#motionplanningik_kinematics).
It deliberately accepts no collision context or geometry. The caller owns the
short contact stroke, joint-limit/convergence checks and any collision policy.

`robot.points_to_attachment(points, *, context=None, ...)` binds current root-frame
object points after caller-owned mask association and body filtering. It uses the
same bounded convex sphere fitter as `mask_to_attachment`, updates the saved
attachment atomically, and does not use old object membership. See the
[point-cloud attachment contract](robot-api.md#robotpoints_to_attachment).
