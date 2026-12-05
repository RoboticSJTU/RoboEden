# Stage 1 capture MCP

The recorder owns the public bridge. Tools never reset the scene or rate image quality. For **what to film**, see the [capture skill](../../skills/robot_video_capture/SKILL.md); for startup and reconnects, see the [runtime](../../skills/robot_video_capture/references/runtime.md).

| When | Tool | Result |
|---|---|---|
| Before recording | `get_observation()` → `start_capture(objects_json, output_directory, config_json)` | Annotate the public initial wrist RGB; start with measured frame 0. Supply absolute file paths and a new output directory. |
| Between shots | `capture_status()`, `get_capture_review(frame_ids?, camera?)` | Get the current token, last action and outstanding clarification; review source frames (default: latest, wrist). |
| Reach a view | `observe_box` | Plan a route to **one** observation pose for **one** object. |
| Film near that view | `track_camera` | Follow a short, ordered local path. |
| Record a moving part | `record_demonstration(token, segment_id, object_id, part_ids, clearance_confirmed)` | Name the visible parts for a standard cycle. The recorder asks in plain language and keeps the camera parked; no conditions or travel values. [How to handle the reply](../../skills/robot_video_capture/references/coordination.md#record-the-demonstration). |
| Deliver or interrupt | `finish_capture(token, model_frames, keep_ranges?)` / `stop_capture()` | Export a tracked overview and modeling videos indexed for every inventory object / stop without declaring success. See [handoff](../../skills/robot_video_capture/references/runtime.md#handoff-and-interruption). |

## The two camera commands

Both take a fresh ready `token`, a new portable `segment_id`, optional `objective` (free text), `kind` (`object` by default, or `overview`) and `record`. Use `observe_box` only to reach a starting view; its endpoint or transit footage is for review. If already well positioned, skip that move. Use `track_camera` with `record="trajectory"` for the actual overview or modeling video, with measured RGB-D and camera poses.

### Reach one observation pose: `observe_box`

Example arguments (replace the token, box and object ID with current observations):

```json
{"token":"CURRENT_TOKEN","segment_id":"cup_view","object_id":"cup","bbox_xyxy":[100,90,180,155],"look_direction_world":[1,0,-0.15],"distance_m":0.35}
```

- `bbox_xyxy`: box on the **current** image of `camera` (default: wrist), in native pixels, origin top left, right/bottom exclusive. Public depth locates the target. The camera being positioned is the wrist.
- `look_direction_world`: optical direction **from desired eye to target**. `distance_m`: desired eye-to-target distance, not travel distance or clearance. Omit either to retain the current viewing side or range.
- Default: `record="endpoint"`. The roll is leveled to the tabletop by default (`level_horizon=true`); this affects roll only. The requested look direction, including its elevation and azimuth, is unchanged. At a vertical look direction the horizon is undefined. Use `level_horizon=false` to preserve roll by minimal rotation if necessary. IK seeds are solved in a batch for the same pose. Only the nearest feasible joint solution is submitted to path planning. No multi-destination input, automatic sweep or alternate viewpoint.
- If IK or route planning returns `not_executed`, use the fresh ready token to retry the same object from a different `look_direction_world`. Change `distance_m` if helpful. Inspect the measured result before filming from it.

### Film a local path: `track_camera`

```json
{"token":"NEXT_TOKEN","segment_id":"cup_rim","object_ids":["cup"],"waypoints":[{"direction_world":[0,1,0],"distance_m":0.03},{"offset_world_m":[0,0,0.02],"look_direction_world":[1,0,-0.3]}]}
```

- Each waypoint starts at the **previous** wrist eye; the first starts at the current measured eye. Specify either `offset_world_m` or `direction_world` **and** `distance_m`. All displacements use world axes. `object_ids` labels the footage; it does not specify destinations.
- `look_direction_world` controls optical direction independently of travel. Omit it to keep orientation on that leg. Translation is straight per leg. When re-aiming, heading and pitch can change together without rolling an upright image. An existing roll is removed gradually.
- Use `kind="overview"` to record the layout, or `kind="object"` for a modeling close-up. Label visible subjects in `object_ids` if using the clip for modeling. Recording mode: `trajectory`. All legs are planned together in one batched track-IK call before execution. No automatic return. If planning either camera command fails, nothing is executed; inspect the reason before choosing what to do next. An interrupted **execution** is different: do not replay it.
