---
name: rgbd-sam3d-object-model
description: Generate one object from a recorded view, review the exported mesh and repair relevant defects.
---

# Single-Object Modeling

Skip generation segmentation and SAM3D for simple blocks, spheres and similar objects; use [direct modeling](../object-model-backup/SKILL.md). Otherwise, work per object from the supplied IDs, authorized references, visible features, output directory and config. A directly invoked subagent does not delegate again. Check `get_model_attempts` before submitting another generation.

1. **Select.** Start with the Scene observation image if supplied. Replace it only if identity or a needed feature is unclear. Preserve frame and crop mappings. Follow [frame selection](../../references/frame-selection.md); stop when a view is useful.
2. **Segment.** Reuse a reviewed mask/job for the same instance and frame. Otherwise reserve the segmentation attempt and call `start_object_segmentation`. Inspect the overlay and choose the intended `mask_index`. Treat scores as advisory; change prompt or view only to fix a deficient mask.
3. **Generate.** Call `start_sam3d_generation` with the selected mask, reason and configured seed. Wait for completion. The native Y-up GLB already has tenfold decimation and UV baking; do not repeat them.
4. **Review.** Compare the exported model with the reference. Accept recognizable shape and key features without cosmetic polishing or topology thresholds. Reuse available previews; call `start_mesh_review(mesh_units="native")` only as needed.
5. **Repair or retry.** Retain an acceptable model and repair only affected geometry in [Blender MCP](../../../../../../../services/mcps/blender/README.md). Preserve unaffected silhouettes, corners, proportions, appearance and openings in the export. A missing handle, interior or part boundary does not justify replacing the whole model. For failed calls or view-limited results, follow the [retry rules](../../references/runtime.md#budgets). If no viable recovery remains and local repair is insufficient, use [backup modeling](../object-model-backup/SKILL.md) and record why.

Return the selected GLB, asset/job metadata, source frame and mask, useful previews and limitations. Keep the original coordinates, source mesh and reproducible edit code with each revision. Native units are not metres; registration establishes scale and placement. The main agent reserves local edits; MCP counts generation attempts. New collisions are generated later from selected metric-local geometry via [CuACD default](../../references/collisions.md), not from private assets or category proxies.
