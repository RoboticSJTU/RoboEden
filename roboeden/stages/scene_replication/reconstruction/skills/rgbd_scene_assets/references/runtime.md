# Inputs, Configuration, and Runtime

Use the maintained scripts under `roboeden/stages/scene_replication/reconstruction/functions/scripts/`, not historical directories. Use Python 3.11 with `scene_assets_mcp`, `roboeden_sapien`, OpenCV contrib, NumPy, SciPy, trimesh, matplotlib and Plotly. MCP `capabilities()` reports interpreter, home and SAM3D paths; paths alone do not verify GPU or weights.

## Input Contract

[Import recorded inputs](recorded-input.md) first. Keep effective config, source hashes, measured camera correspondence and source-frame/time and crop mappings.

- `scene_rgb.mp4`: authorized video on the delivery timeline.
- `calibration.json`: `width,height,K,distortion,pixel_center_offset`; K must match the image size.
- `depth_manifest.json`: `rgb_sha256,fps,width,height,K,pixel_center_offset,sensor,frames`. Sensor declares `units="metre"` and optical-axis Z in `depth_quantity`. Each frame has `frame_id,timestamp_s,depth_path`. NPZ key `depth` is float32 H×W on the RGB pixel grid, NaN for invalid depth. Do not substitute ray distance or interpolate sparse depth.

## Initialization

Build `inventory.json` from visible evidence, e.g. `{"objects":[{"id":"readable_unique_id","description":"visible identity","articulated":false}]}`. Use the reviewed recording inventory, never private scene truth. Set any configuration overrides before init.

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/replication_runtime.py init --input "${NORMALIZED_INPUT_DIR:?}" \
  --inventory "${INVENTORY_JSON:?}" --config "${NORMALIZED_INPUT_DIR:?}"/runtime_config.json \
  --receipt "${NEW_RUN_RECEIPT_JSON:?}"
```

This uses the same implementation as `create_rgbd_run(input_directory,runtime_config,inventory_json)`. It returns `run_id,directory,pipeline_directory,runtime_config`, uses `recorded_rgbd` with recorded cameras and freezes budgets. Init requires no VGGT/SfM or checkpoint. Use the launcher's run-specific `SCENE_ASSETS_HOME` (`scene_assets/`) for standalone scripts. Runs have separate ledgers and worker locks; heavy jobs queue within each run. Resume from the receipt. Do not re-init to reset counters or use legacy `start_stage`, `start_replace_mesh` or historical validation/report interfaces.

## Budgets

Use only the frozen `runtime_config.json.retries`. Defaults: four SAM3D attempts per object (one initial, three retries); five local revisions; one initial plus five feedback revisions each for backup and articulation. Consult the snapshot for other budgets. Role startup/feedback uses `runtime_config.agents`; do not change models or quotas independently.

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/replication_runtime.py reserve --run "${RUN_DIRECTORY:?}" \
  --stage registration_attempts --object-id "${OBJECT_ID:?}" --feedback 'Concrete correction objective'
```

Use the matching retries key, `object-id=scene` for scene roles and stable `object_id_frame_id` for segmentation. Failed/cancelled reservations still count. `start_sam3d_generation` counts generation automatically and `reserve_backup_revision` counts backup feedback; do not double-reserve. Resume existing jobs by ID; report new inference and infrastructure failures as such.

**SAM3D retries:** Retry a failed call (including OOM) or a viewpoint-limited result only when recovery is viable. Use one stable object ID across frames, masks and candidates; failed/cancelled submissions count. Check `get_model_attempts`, wait for the prior job to terminate and record the defect and correction. For a bad view, segment a materially better recorded frame. For transient GPU pressure, wait and serialize; do not stop services, kill unrelated jobs or submit duplicates. Stop at the first acceptable result; use backup only if recovery is unavailable or the budget is exhausted and local repair is insufficient.

## Dependency-First Scheduling

Start the next useful job for a ready object. Prioritize modeling masks and generation over speculative batch segmentation. Reuse an existing mask or export before submitting work. Keep GPU batches small; use CPU time for review while a necessary job runs. No advance call-count or separate scheduling report is required.

## Outputs and Coordinates

- `image_selection.json`: bind the reviewed inventory with `inventory_path,inventory_sha256`. Add `objects[id]={image_selected:true,mesh_path,mesh_sha256}` as each reviewed mesh is ready. Keep its reason, evidence and limitations with that decision. Older `main_reviewed/status` manifests are supported. The [orientation decision](registration.md) can live in the entry under `orientation_review`.
- Mask manifest: `frames=[{frame_index,static_approved:true,objects:[{object_id,mask_path}]}]`. Resolve mask paths relative to the manifest. Keep original full-resolution masks and useful visibility/truncation notes. A frame or object entry can specify `split:"validation"` for a spare diagnostic view; the object setting overrides the frame. New runs otherwise use all selected views for fitting. Older frozen stride configs retain their frame defaults. Reserve at least one usable fitting view per object.
- `fit.json`: `world = R @ diag(xyz_scale) @ native_vertex + translation`. `T_world_model_rigid` has only R,t; `model_to_world` includes scale. Do not transform `placed_model.glb` again. Metric-local meshes bake only scale and retain the rigid pose. Native Y-up does not imply metres.

Mass, friction and joint settings are estimates. Record them with the asset. Robot-arm settings remain in `runtime/libraries/config.toml`. New collision resources use [CuACD default](collisions.md) (`collision.backend="cuacd",collision.profile="default"`). Install pinned CuACD in the main environment, not SAM3D Python. Do not change frozen snapshots or source/robot assets.

## MCP Session Compatibility

If the MCP session lacks current interfaces, use the maintained init CLI or model job CLI without restarting services or redoing old jobs:

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/model_jobs.py generate --request "${GENERATION_REQUEST_JSON:?}"
```

| Operation | Request fields |
| --- | --- |
| `segment` | `run_id,object_id,image_path,prompt,source_frame,timeout_seconds` |
| `generate` | `run_id,object_id,segmentation_job_id,mask_index,selection_reason,feedback,seed,timeout_seconds` |
| `attempts` | `run_id,object_id` |
| `reserve-backup` | `run_id,object_id,baseline_mesh,feedback` |
| `poll` | `job_id` |

These use the corresponding MCP arguments. Keep persistent job IDs/receipts; wait for terminal status and inspect quality. Do not create bypass runs.

## Skill-Development Profile

Use [semantic-first registration](registration.md): lock direction from visual evidence, then make bounded per-axis-scale/translation adjustments. No free-rotation or silhouette-optimization loop. Use [the usability review](validation.md#skill-development-usability-gate), not residual thresholds. Keep the Stage 3 bundle contract unchanged.
