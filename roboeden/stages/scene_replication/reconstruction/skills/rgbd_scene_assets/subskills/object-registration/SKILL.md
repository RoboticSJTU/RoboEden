---
name: rgbd-object-registration
description: Align direction and key features first, then adjust approximate size and placement without rotating the model.
---

# Semantic-First Registration

Use only authorized observations and selected assets. Do not use FoundationPose or source-scene truth. Reuse the responsible agent’s visual decision; no second sign-off.

1. **Select views.** Start with one or more [informative RGB-D frames](../../references/frame-selection.md) of the same object pose and articulation state. Keep measured extrinsics and calibrated intrinsics fixed. Restore instance masks to full resolution and keep originals separate from derived filtering and fusion.
2. **Set direction.** Compare native model renders with RGB. Match up and signed feature directions rather than category conventions or point-cloud scores. Record rotation and feature correspondence; explain genuinely equivalent orientations. Unresolved direction stays unresolved.
3. **Set size and support.** Use measured depth and relative layout. Partial point bounds are an initial estimate, not full dimensions. Allow positive scale factors on each native axis. Check the resulting metric size of manipulation-critical features against the views that show their boundaries. If the overall scale is sound but a handle, opening or support has the wrong local dimensions, repair that feature rather than rescaling the entire object. Identify the actual supporter; use a plane only when observed and do not pull stacked objects onto the table.
4. **Fit and review.** `fit_model.py` fixes the reviewed rotation and makes one bounded scale/translation adjustment if needed. Review direction and features, then approximate size, layout and support in known-camera renders. Reuse the assembled preview when available. If a defect remains, fix its cause only. A new direction needs a new visual decision, not more optimizer iterations.

## Tools and Inputs

Select one object before registration; other objects need not be ready. Reserve `registration_attempts` once for the initial review/fit cycle, again only for a defect-driven retry. Segmentation uses its own budget. See [runtime](../../references/runtime.md#budgets) and [scheduling](../../references/runtime.md#dependency-first-scheduling).

Run from the repository root:

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scripts/fuse_observations.py \
  --poses "${CAMERA_POSES_JSON:?}" --depth-manifest "${DEPTH_MANIFEST_JSON:?}" \
  --masks "${SEGMENTATION_MANIFEST_JSON:?}" --config "${RUNTIME_CONFIG_JSON:?}" \
  --output "${NEW_OBSERVATIONS_DIR:?}"

python roboeden/stages/scene_replication/reconstruction/functions/scripts/fit_model.py \
  --observations "${OBSERVATIONS_JSON:?}" --object-id "${OBJECT_ID:?}" --mesh "${SELECTED_NATIVE_GLB:?}" \
  --acceptance-manifest "${IMAGE_SELECTION_JSON:?}" --config "${RUNTIME_CONFIG_JSON:?}" \
  --orientation-review "${ORIENTATION_REVIEW_JSON:?}" --output "${NEW_FIT_DIR:?}"
```

Use optical-axis Z, calibrated K and measured `T_world_camera` for back-projection. Use `--plots` for diagnostic point-cloud views, or `fuse_observations.py --plot-existing <observations-dir>` later. New runs skip plots by default; frozen configs without `fusion.render_diagnostics` keep their original plot outputs. Fusion and reviewed placement work without a tabletop estimate. Small masks may have few valid samples: do not infer full dimensions from them. Verify any observed support plane; a dominant plane is not necessarily the tabletop.

If direction is unclear, leave the orientation decision unset to obtain a review template and, if support is known, optional unranked candidate meshes, not a selected fit or `fit.json`. Then submit the reviewed direction in a new output directory. Native Y-up does not constrain final rotation. Use SAM3D's inferred pose only as a candidate after verifying its export/camera conventions. See the [review schema and fitting parameters](../../references/registration.md); keep the frozen `[fitting]` config.

## Completion and Repair

Return the selected fit, direction/feature notes and limitations. Keep `xyz_scale[3]`, `T_world_model_rigid` and `model_to_world` intact. Placed GLB is already in world coordinates; metric-local export bakes scale only. Keep diagnostics outside the unchanged bundle. Do not split articulations here. Held-out evidence used to select or repair a result is thereafter diagnostic.

Use [local edit guidance](../../references/gates.md#model-adjustments-before-and-after-registration) for component proportions or defective geometry. Reuse valid placement and recheck only affected features; do not edit to improve a residual score.
