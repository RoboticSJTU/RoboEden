# MCP API

## Tool Inputs

| Tool | Parameters | Purpose |
|---|---|---|
| `view_localized_target` | `target_prompt, target_hints` | Locate a target with current valid depth, then plan and execute wrist-camera motion |
| `grasp_with_vertical_lift` | `target_prompt, target_hints` | Grasp and lift vertically; grasp poses may be tilted |
| `grasp_mug_rim_with_vertical_lift` | `target_prompt, target_hints` | Pinch an upright open mug rim and lift vertically |
| `place_on_horizontal_surface` | `destination_hints, destination=None` | Use held-object memory to lower onto a near-horizontal support surface and retreat upward |
| `human_help_apple_to_table` | No parameters | Simulate human assistance returning the floor apple to the table without robot grasping |

- `target_prompt`: a label for the boxed target.
- Placement uses the current held-object estimate, not an object-name selector. Without held-object memory it returns a not-executed explanation. An estimate does not establish a secure grasp; judge from images.
- `destination`: an optional semantic label. Nonempty destination boxes are always required; there is no unboxed support-search fallback.
- `target_hints` / `destination_hints`: required nonempty lists of target boxes in current cached images, at most one per camera; the latter selects only the placement surface.

Hint format:

```json
{"camera_id":"wrist","bbox_xyxy":[0.1,0.2,0.7,0.8]}
```

`camera_id` identifies the image source, not the target-depth camera scope. Coordinates are normalized by image width and height to `[0,1]`. Hints can distinguish multiple instances sharing a name. Skills read cached observations themselves; callers do not pass `observation_id`.

### Geometry Sources

The product path uses `box_perception.acquire_target`. Calibrated box frusta constrain current valid RGB-D; a nearby support slab fitted outside the original box is removed from target candidates only. Spatial clustering selects the instance; competing central clusters return `target_geometry_ambiguous`. The original complete obstacle cloud is unchanged. Selected fused rows are associated back to original depth pixels to generate geometric masks for the existing grasp generator. No rectangle fill or synthetic depth is passed as an object mask.

Target topology correction retains its shared/per-skill configuration, but runs after box/support/cluster selection. `target_cloud_radius_m` and `target_cloud_max_isolated_points` override package defaults; zero disables this optional correction, not initial geometric localization. Candidate masks reflect the final selected cloud.

Before placement, current depth near the measured gripper is clustered. A credible local cluster rebuilds attachment spheres even when old spheres already covered it. Only bounded, non-depth-contradicted prior extent is retained as an estimate. When current depth is missing or ambiguous, placement uses grasp-time depth geometry propagated with the measured gripper pose, including its existing extent and attachment. Feedback explicitly identifies this memory estimate, not a fresh observation. The fallback is shared behavior, not specific to a destination or object instance. Release, reset, or explicit memory discard still prevents reuse. This happens at place entry, after the previous action's protected return; it does not change the return postlude. Initial observed grasp geometry is still needed for lift and return collision checking.

Required destination boxes constrain support-plane fitting and placement sites. Whole-footprint checks reject sites crossing the observed support boundary or gaps; the box is not interpreted as free space. `target_prompt` and `destination` are labels, not model prompts. Environment clouds and returned images still include all configured public cameras; evaluation cameras are excluded.

Completed manipulation trajectories automatically invoke the protected return-to-ready postlude before returning final RGB. It maintains the gripper and plans with estimated held geometry when applicable; AP does not invoke it. This is not a selectable tool or an extra planner step. The operator controls [automatic_return.toml](../src/action_skills/automatic_return.toml); Stage 3 must not change or bypass it. A failed return produces partial feedback, even if the preceding manipulation trajectory completed.

Skill-specific parameters are read only from [config.toml](../src/action_skills/config.toml), once at the start of each action. The executing trajectory uses that configuration snapshot. Developers maintain it; the planner neither edits it nor overrides these parameters through MCP. Deployed skill workers mount the configuration directory read-only.

| Action | Setting | Default |
|---|---|---|
| All three robot actions | `camera_ids` | `"all"`: all configured robot cameras. Developers may instead supply camera names; this restricts target geometry and grasp-candidate sources, not environment clouds or returned images |
| grasp_with_vertical_lift | `max_candidates / max_anchors / roll_samples` | `3072 / 192 / 8`; omitted keys inherit the corresponding selected foundational package configuration |
| grasp_with_vertical_lift | `lift_m` | `0.12` meters; 0 means no lift |
| place_on_horizontal_surface | `pose_sampling` | `{ max_sites = 4, yaw_samples = 8 }`: up to 4 sites and 8 orientations about the support normal per site |
| place_on_horizontal_surface | `retreat_m / max_release_raise_m` | `0.12 / 0.02` meters: retreat distance / allowed extra release-pose raise; zero retreat stops at release |
| view_localized_target | `pose_sampling` | Azimuth spacing 45°, elevations −45/0/45/90°, roll 0°, distance offsets 0/0.1/0.2 meters, 3 samples per constrained axis |
| view_localized_target | `distance_range_m` | If omitted, camera valid-depth range minus the depth margin at each end |
| view_localized_target | `angle_constraints` | Each axis unconstrained by default |

Observation sampling also includes the current azimuth/elevation, roll nearest to the current orientation, and distance midpoint and far endpoint. Distance offsets start at the near endpoint and are clipped; duplicates are removed. `pose_sampling` configures candidate generation, not successful IK or path counts.

### view_localized_target Distance and Angles

```toml
[view_localized_target]
distance_range_m = [0.4, 0.6]

[view_localized_target.angle_constraints]
azimuth_deg = [-90, -30]
elevation_deg = [40, 70]
roll_deg = [-20, 20]
```

- **Distance**: straight-line distance in meters from camera optical center to target-cloud center (coordinate-wise median); the camera faces that center. Depth validity is still checked along optical Z.
- **Clipping**: both distance endpoints are clipped to the valid-depth interval. A wholly out-of-range interval becomes a single point at the nearest boundary. This records `distance_range_clipped` rather than failing solely for being out of range. The warning, original range, and effective range go to planning logs, not the planner.
- **Azimuth**: XY-plane angle of the target-to-camera direction in the root frame; +X is 0°, positive toward +Y, range `[-180,180]`.
- **Elevation**: angle of the target-to-camera direction above the root-frame XY plane, positive toward +Z, range `[-90,90]`.
- **Roll**: right-handed rotation about camera optical +Z, range `[-180,180]`. At zero roll, image up follows projected root +Z; at elevation poles, azimuth defines image right as `[-sin(azimuth), cos(azimuth), 0]`.

Axis constraints are independently optional and apply together when set. Azimuth and roll allow intervals crossing ±180°, such as `[170,-170]`; distance and elevation bounds must be ordered.

Candidates undergo depth, field-of-view, and known-occlusion filtering before batched IK. Feasible solutions rank by valid target coverage, then joint distance. Paths are solved in batches of four, proceeding to the next batch after failure. Within a successful batch, higher coverage is preferred, then shorter paths. Coverage is an estimate from the current cloud; full-object visibility is not required. Execution preserves the current gripper signal when no object is held, otherwise maintaining a closed gripper. It returns RGB without segmenting again.

## Planner Feedback

The three robot tools return MCP content lists containing only `TextContent` and `ImageContent`:

1. A JSON text block containing `status` and, for non-success, `reason`.
2. `Camera: <name>` text and a native PNG image for each camera.

Non-success explanations distinguish known support-surface, site, gripper-clearance, retreat, and observation-configuration problems. Not finding a solution describes this planning attempt, not a lack of robot capability. Numerical and solver details remain in logs.

Success example:

```json
{"status":"completed"}
```

Not-executed example:

```json
{"status":"not_executed","reason":"No complete grasp-and-lift trajectory was found; no action was executed."}
```

| status | Meaning |
|---|---|
| `completed` | Whole trajectory execution completed, without explanation; not a task-success judgment |
| `not_executed` | No execution, for example no usable target geometry or complete path, or the episode has ended |
| `failed` | Observation, configuration, initialization, or planning error before execution |
| `partial` | Interrupted execution, unknown command outcome, or completed execution without all final images |

Every call entering the skill controller, successful or not, ends with one `get_observation()` call to read the last executed step's cache without accessing native bridge again. Missing final images produce a brief explanation rather than substituting old images.

The planner receives no depth, point clouds, masks, held-geometry arrays, trajectories, planning details, or log paths; a concise uncertainty note identifies use of grasp-memory geometry; the service does not duplicate results in `structuredContent`.

## Host Logs

The host sets `--log-dir`, defaulting to `<host output>/control/logs`. This path is not an MCP parameter.

```text
logs/
  actions.jsonl         # Actions, inputs, start/end, and returned status
  <action_id>/
    events.jsonl        # Phase changes and final-observation reads
    result.json         # Internal result, configuration, memory, receipts, geometry, timing, errors
    planning.json       # Diagnostics returned by planning functions
    perception.json     # Target-geometry summary
    refinement.json     # Placement envelope-refinement summary
    execution.json      # Received executor receipt
    trajectory.npz      # Complete commands and theoretical endpoints
    trajectory.json     # Phase boundaries, gripper signals, and control period
    final_camera_*.png  # Same RGB as returned to the planner
```

Files are generated only for phases actually reached. `result.json.planner_feedback` stores public status; `final_images` maps camera names to files. Internal execution status is retained separately. `--diagnostics` additionally saves perception/planning arrays and collision-failure diagnostics.

Log-write errors go to stderr without changing action status. Held-object memory is stored separately in `<control output>/memory/` for later skills.

### Deliberate mug rim-wall grasp

`grasp_mug_rim_with_vertical_lift(target_prompt, target_hints)` selects an
upright open mug and pinches its wall with one finger inside the cavity and one
outside. It deliberately inserts below the observed rim before closing and
lifting. Hints cover the whole mug, including its handle. Requires overhead
access and sufficient cavity/finger/palm clearance; normal full-object collision
checks and the protected automatic return apply. Insertion and candidate
sampling are developer configuration, not planner parameters. Completion is not
proof of stable holding or upright subsequent placement.
