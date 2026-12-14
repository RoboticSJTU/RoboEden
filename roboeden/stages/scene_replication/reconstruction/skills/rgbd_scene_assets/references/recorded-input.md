# robot-video-capture Output Integration

Use only the specified Scene observation `recording/`, not `recording.work/`. Do not rerecord or launch the demonstration host. `frame_id` and `video_time_s` index the edited delivery; measured `time_s`, `step_index` and `source_frame_id` may jump at cuts. Each delivered frame retains aligned RGB-D and measured extrinsics. Never interpolate across cuts or treat them as motion.

Authorized inputs include `scene_rgb.mp4`, this recording's auxiliary `<camera_id>.mp4` files (`external.mp4` for FR3; legacy `agentview.mp4`), `calibration.json`, `frames.json`, `depth_manifest.json` and referenced depth, `segments.json`, `initial_objects.json`, initial RGB/box overlays, optional Scene observation `model_images.json` and recorded robot data. Recorded completion notices can clarify demonstrated actions. Do not read sibling `scene_control`, private scenes, CAD or ground-truth states. Never back-project third-person RGB with wrist depth.

## Import and Startup

Run from the repository root. For reconstruction, import once: normalization includes the full input check before writing. Use `--check-only` **instead** for a standalone inspection. The CLI reports per-phase frame counts and elapsed time on stderr; stdout remains the JSON receipt.

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/import_recording.py --input "${RECORDING_DIR:?}" \
  --output "${NEW_NORMALIZED_INPUT_DIR:?}"
```

The importer checks counts/timing, calibration, rigid extrinsics, segment continuity, initial boxes and depth shape/type. It normalizes pixel centers and invalid depth (zero to NaN), records timing and hashes, and starts no reconstruction jobs. Videos and compliant depth may be hard-linked: treat both copies as read-only. Use new files for revisions; never overwrite shared inodes. Inspect any failed partial import before cleanup and use a new output directory.

| Output | Use |
| --- | --- |
| `runtime_config.json` | Use this for init. It preserves budgets and sets `localization.source=recorded_camera`. |
| `camera_poses.json` | Measured extrinsics for all frames, re-anchored to wrist frame 0. Keep the original-world mapping. Do not interpolate or recompute from commands. `K_integer_center` applies the pixel-center offset once. |
| `depth_manifest.json`, `rgb/` | Registration data only for frames with actual depth. Legacy frames without depth may still serve modeling or motion review in the video. |
| `recording_segments.json`, `initial_objects.json` | Unchanged recording annotations. |
| `inventory_seed.json` | Initial names, boxes and IDs. Optional `model_image` gives the selected wrist RGB path (relative to normalized input), hash, camera, delivered frame ID and source frame ID. |
| `recording_provenance.json` | Source directory, hashes and transform formulas. |

Inspect each supplied image first. Missing or inconsistent optional hints do not block import: see receipt warnings and choose from the recording instead. Write `inventory.json` with stable IDs, features, articulation flags and evidence; preserve original-ID mappings when correcting or adding targets. Then [initialize the run](runtime.md#initialization) with the normalized input and its config. Resume from the receipt, not a new init.

## Using Existing Segments

Reuse `purposes` and `object_ids` across useful targets and tasks; `kind` is the capture route. For older recordings without `purposes`, infer roles from images. Do not duplicate footage or ask the user to annotate again. Verify actual states and boundaries; overlap or refine `[start,end)` with evidence and retain delivered frame numbering.

For closed-state registration, use valid measured extrinsics and depth from that state only. [Use any informative same-state wrist view](frame-selection.md); reuse masks rather than resegmenting. Initial boxes identify instances; they are not reusable masks.

## Tabletop and Review

`fuse_observations.py --poses <camera_poses.json>` uses RGB/SAM3 masks and measured depth. Fit support from training-frame background, not source table height. Check actual RGB and point clouds to confirm the tabletop and upward normal. If needed, exclude robot, wall or floor points using observation-derived masks and refit. Record the horizontal-support assumption; this is an estimate. Missing support does not block object fusion or a reviewed fit. Before assembly, use a support-revealing view from the same recording in a separate fusion if necessary (`objects: []` is valid; exclude non-support regions). Use those observations for the scene preview; no object refit is needed unless the support changes its placement.

## Recording world is not the deployment base

In a robot capture, `deployment/deployment.json` selects the acquisition robot and camera file.
The journal records that selection before frame 0. Finalization binds the retained calibration,
source URDF, measured FK joint order, frames and intrinsics in `frame_binding.json`; the importer
checks all synchronized camera poses against CPU FK before normalization. A legacy capture can
be bound only if its retained deployment and measurements establish the same correspondence.
Do not pick a profile by its name, fit an offset to the video, or change a measured root pose.

`T_A_B` maps B into A. For recording world W and measured base B, a wrist pose is
`T_W_B @ FK_B_parent(q) @ T_parent_camera`; a world-fixed optical mount is already
`T_W_camera`. Normalized reconstruction uses `inverse(T_W_C0) @ T_W_Ci`. Bundle scene
geometry uses `T_B_C0 = inverse(T_W_B0) @ T_W_C0`. Offline observations stay in W;
only a live scene host uses the runtime world's base transform. The recording manifest's
camera selection is independent of the runtime robot configuration in `bundle.json`.
