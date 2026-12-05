# Action Tools API

The package root exports `prefer_downward_grasps`; import other functions from their submodules. These capabilities are internal to skills, not registered MCP tools.

## Data Conventions

- `T_A_B` transforms coordinates from B into A. Target and environment point clouds are `(N,3)` arrays in the root frame, in meters.
- Joint paths follow Robot's full joint order; revolute joints use radians. Observation azimuth/elevation/roll parameters and results suffixed `_deg` use degrees.
- `snapshot` carries images, calibration, measured joints, planning references, and base/end-effector poses; masks align with their images.
- `attachment` contains `(S,4)` collision spheres (center and radius) in the object's local frame, and `T_eef_object`.
- `plan_grasp`, `plan_lift`, `plan_placement`, and `plan_view` return `(solution, diagnostics)`. `solution=None` means no solution was found in this attempt; input or runtime errors may raise exceptions.

## Product box geometry

`box_perception.acquire_target(snapshot, prompt, prepare_environment, timing, *, hints, camera_ids=None, directory=None, config_path=None, target_radius_m=None, max_isolated_points=None)` returns `(snapshot, masks, points, environment, records)`. `hints` must contain at least one normalized current-image box. This path removes a supported background slab, selects a depth cluster, applies optional topology correction, and generates depth-associated masks from the final cloud. Ambiguous clusters fail with `target_geometry_ambiguous` rather than choosing an arbitrary identity.

`box_perception.box_points(snapshot, cloud, hints, *, camera_ids=None)` returns source row indices and aligned geometric ROI masks. Placement uses it to constrain the support plane using current RGB-D.

`held_geometry.refine_payload(...)` accepts the payload propagated by `SceneMemory.payload(snapshot.T_root_eef)`. A usable local depth cluster refines its attachment; missing or ambiguous depth retains the grasp-memory object points, extent, normal, and attachment instead of blocking placement. In this fallback, diagnostics report `reason=ok`, `geometry_source=propagated_grasp_memory`, `holding_confirmation=false`, and a separate `observation_reason`. `cluster_points` is empty because no current source rows were associated; measured robot-plus-attachment self-filtering still runs before attached planning. No current-depth or holding-label whitelist is required. This is not secure-grasp confirmation. No-held, released, discarded, or reset memory remains unavailable rather than fabricating geometry.

## Shared geometry

| Entry point | Purpose |
|---|---|
| `view_planning.depth_interval(camera, margin)` | Return the depth interval for observation poses, or `None` if unusable; does not process depth images |
| `perception.capture_views(...)` | Read all configured robot cameras and build geometric observations without changing input depth images |
| `perception.masked_object_points(...)` | Extract raw target points using masks, projections, and depth consistency; `return_indices=True` returns source-cloud row indices without correction |
| `target_cloud.refine_target_cloud(...)` | Correct target membership in an observed voxel cloud, returning stable original-row indices and diagnostics; never edits environment geometry |
| `perception.mask_in_hint(...)` | Project valid-depth points into the specified RGB box; the source camera need not have depth |
| `geometry.without(points, removed)` | Remove cloud rows coincident with supplied points, within 1 micrometer |
| `geometry.PlanningGeometry(...)` | Build a collision context from a point cloud; `derive()` filters body/payload points and optionally attaches a payload model |
| `payload_geometry.estimate_payload_extent(...)` | Supplement bottom-extent estimates using nearby planes; retain visible points when no estimate is available |


### Target-cloud completion and isolated clusters

`acquire_target(..., config_path=None, target_radius_m=None, max_isolated_points=None)`
reads `[pointcloud.target_postprocess]` from the supplied shared packages config
(otherwise the pointcloud package's bundled config). Explicit non-None arguments
override config values independently. Defaults are `radius_m=0.02`, `max_isolated_points=8`. Zero for either disables
both corrections; invalid values fail before geometry processing.

The radius is an inclusive Euclidean distance in metres, used for connectivity
and the maximum distance of every added point to the retained target. The size
budget is **per connected component**, not a limit on component count. Counts
use distinct fused cloud points (one per occupied voxel in the normal pipeline),
not RGB pixels; changing fusion resolution changes the physical size budget.

1. Use the selected cluster's depth-consistent rows from the body-filtered environment.
2. Cluster those rows at `radius_m`. Preserve every tied-largest component and
   components larger than the budget. Remove other small disconnected components
   (necessarily farther than the radius from all retained components).
3. Remove the **original** target rows from the full environment and cluster the
   residual cloud, without spatial cropping. Recover a residual component only
   if its size is within budget and **all** its points are within the radius of
   retained target rows. A component connected to a table outside the local
   neighborhood is therefore not a small recoverable fragment. Growth is one
   pass; recovered points never seed further growth.
4. Recovery also requires every point to project depth-consistently into a
   selected target-source camera and satisfy supplied image hints. Unselected
   cameras still contribute obstacles and full residual connectivity.

Dense radius graphs use exact cell contraction: internally connected cells are
represented in a smaller graph, and possible cross-component connections are
verified against original points. This is not output downsampling or approximate
clustering. Sparse inputs retain the direct radius graph. Distance-to-target
queries are skipped for residual components already excluded by size/eligibility;
full-environment connectivity and the inclusive distance threshold are unchanged.

`records["target_cloud_postprocess"]` contains resolved settings, counts, and
reason. Optional `perception.npz` includes raw boxed `raw_target_points`,
topology-only `added_target_points` and `removed_target_points`, and final `points`.
All coordinates, input arrays, original masks, and environment collision points
remain unchanged. Grasp-candidate generation uses depth-associated masks from the final corrected cloud.
Target geometry, attachments, and view localization use those same selected cloud rows.

This is conservative local repair, not object recognition or shape completion.
Large missed regions, connected support surfaces, and large disconnected false
positives are not corrected. A tiny separate object within the radius can still
be ambiguous; incorrect agent target identity cannot be repaired geometrically.
Real disconnected target fragments within the size budget may be removed.

Low-level use: `refine_target_cloud(cloud, selected_indices,
options=TargetCloudOptions(radius_m=.01, max_isolated_points=8),
eligible_indices=None)` returns `TargetCloudResult(keep_indices, added_indices,
removed_indices, diagnostics)`. Indices refer to original input order. Optional
eligibility limits recovery only, never the cloud used for connectivity. The
low-level function is CPU-only and uses explicit options/dataclass defaults;
only `TargetCloudOptions.from_config` and `acquire_target` read configuration.

## Grasp and Lift

```python
solution, diagnostics = plan_grasp(
    robot,
    generator,
    snapshot,
    masks,
    settings=settings,
    environment=environment,
    planning_state=open_gripper_state,
    object_points=target_points,
)
```

`grasp_planning.plan_grasp` generates candidates from the initial observation, then applies contact-width filtering, batched IK, candidate ranking, approach-path planning, and lift planning with an attachment. The caller supplies an open-gripper planning state; execution gripper signals are compiled separately.

`settings` includes `config_path`, `point_radius_m`, `approach_m`, and `track_spacing_m`, with optional `lift_m`, `grasp_orientation_weight`, and three grasp-sampling parameters. The solution includes `transit/approach/lift`, the attachment, and associated planning contexts.

`grasp.prefer_downward_grasps` ranks by grasp score and downward preference without discarding candidates. `lift_planning.plan_lift` checks straight, fixed-orientation lifts from the grasp endpoint against the scene with the payload attached. The example samples 36 rolls (10° spacing) per geometric closing axis before candidate budgeting and filtering. Contact IK batches up to 512 poses. For each batch of up to 32 ranked poses, approach Track IK and transit planning handle up to two arm branches per pose (64 paths). For terminal motion, batch up to two ranked grasp endpoints and all 73 directions per endpoint: world up, then 10° and 15° tilt rings at 10° azimuth intervals. Each endpoint forks the observed collision cloud with its own payload transform. The first pass tracks from known joint states; if none completes, retry eligible endpoints with 12 seeds. Reject colliding starts without reseeding. Return the first complete path by endpoint rank and direction order in the pass. These solver passes do not execute motion.

## Placement

1. `held_geometry.refine_payload` clusters near-gripper points after robot-body filtering and selects the cluster near remembered geometry. It rebuilds the attachment from observed local depth and bounded occluded priors; unavailable or ambiguous clusters retain propagated grasp memory.
2. `placement.placement_candidates` fits the target support plane, samples sites and orientations according to `max_sites/yaw_samples`, and returns `(poses, gaps, diagnostics)`. Coarse filtering checks support extent and gripper clearance; crowding affects ranking. It does not solve IK.
3. `place_planning.plan_placement` batches IK, selects the closest collision-valid IK branch per release pose, computes descent, and checks collisions. It retains up to eight feasible tabletop orientations per site, batches approach-path planning, then batches up to four release poses in increasing approach/descent cost. A CUDA Track IK step spans all poses and 73 directions per pose. Full native state and swept-motion validation stay in the correct predicted release scene. For the standard tabletop action, fork the updatable obstacle index before applying each pose's exact filtered point removals/additions. Transit and other candidate worlds stay unchanged. Only expand to 12 seeds if the whole window is blocked with one seed; preserve pose rank and direction preference within a pass.

```python
solution, diagnostics = plan_placement(
    robot,
    snapshot,
    config_path=config_path,
    motion=motion_settings,
    environment=environment,
    payload=payload,
    target_points=destination_points,
)
```

`payload` includes `object_points`, `attachment`, `T_root_eef`, and `cluster_points`, with optional `support_points`, `support_normal`, and `evidence`. With `target_points=None`, nearby support surfaces are sought in the environment. The solution includes `transit/descent/retract`, release and final end-effector poses, and each segment's collision context.

Contact segments check robot/environment collisions; payload contact is relaxed only near the target plane. `plan_placement` places the target point cloud at the theoretical release pose. `plan_empty_retreat` filters robot-body points and computes retreat with the gripper open and no attachment, returning `(path, diagnostics)`; zero distance returns the release pose directly. Its `directory` parameter specifies the diagnostic NPZ file path.

## Observation Motion

`view_planning.plan_view` takes target points, the environment, distance range, angle constraints, and sampling configuration. It checks valid depth, field of view, and known occlusion before batched IK; feasible results rank by the fraction of visible valid target samples, with joint distance breaking ties. Paths are planned in batches of four; failed batches advance to the next. Within a successful batch, better coverage is preferred, then shorter paths. Returns `path/camera_id`.

Only some target samples need satisfy depth and field-of-view requirements. See [skill configuration](../../library_mcp/docs/api.md#developer-configuration) for distance/angle definitions and sampling defaults.

## Trajectory Compilation

`motion.motion_settings(shared)` reads Cartesian trajectory spacing and joint execution speed.

`motion.command_trajectory(robot, observation, segments, *, speed, control_dt)` returns `(commands, phases)` without executing robot commands. Each segment is:

```text
(name, full_joint_path, gripper_signal, hold_steps)
```

Interpolated paths follow the observation's arm joint names; the last column is the gripper signal: 0 closed, 1 open. Phase records contain `name/start/stop/gripper` with `[start, stop)` intervals. Planning finger-joint values are separate from execution signals; for example, grasp lifting is planned open but executed with the gripper held closed.

## Scene Memory

`scene_memory.SceneMemory(directory, *, scope)` stores summaries in `scene_memory.json` and active held-object local geometry in `held.npz`.

| Method | Purpose |
|---|---|
| `record_observation` | Record observation provenance and target-point counts |
| `synchronize` | Initialize empty memory from observation ID, step, and base pose, or flag external observation changes; a step rollback clears the held-object estimate |
| `bind_held` / `payload` | Store local geometry / propagate using the caller's current end-effector pose; gripper-relative geometry remains an estimate |
| `release` | Record a confirmed open-gripper command and clear the held-object estimate |
| `forget_held` | Set `held` to `None`, clear held-object files, theoretical endpoints, and optional robot attachment without sending commands; grasp entry calls this before planning |
| `clear` / `flush` / `summary` | Mark uncertainty / save / read a summary |

## Timing and Diagnostics

`timing.Timings` provides `measure/call/snapshot`. Phase recording is off by default; the skill controller enables wall-clock phase timing without synchronizing CUDA. `diagnostics.diagnose_collision` records representative failed states on demand; filter overlap is diagnostic evidence, not an exact collision pair.

`diagnostics.save_arrays(path, **arrays)` saves optional NPZ evidence. Storage failures go to stderr without blocking actions. Planning functions' `directory` is usually a diagnostic output directory, and `debug=True` enables extra collision diagnostics. These records do not affect action selection or execution authorization.
