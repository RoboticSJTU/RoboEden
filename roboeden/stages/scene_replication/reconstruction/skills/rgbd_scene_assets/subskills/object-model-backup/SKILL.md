---
name: rgbd-object-model-backup
description: Build simple objects directly or replace unusable generated geometry from recorded images.
---

# Direct and Backup Modeling

Use this route first for simple blocks, spheres and similar objects; skip SAM3D. For other objects, use it only when generation cannot recover or the result is broadly unusable and local repair is insufficient. Follow the [SAM3D retry budget](../../references/runtime.md#budgets); a first failure alone does not require fallback. Do not spend retries merely to justify replacement. Record why replacement is necessary.

1. **Build.** Use the supplied object/run IDs, authorized references, features or defect, output directory and config. Match visible shape, color, proportions and openings in [Blender MCP](../../../../../../../services/mcps/blender/README.md). Record plausible hidden completion as an estimate. Keep any source candidate.
2. **Export and review.** Export a self-contained native Y-up `model.glb`. Complete affected surfaces without closing intended openings. Compare the export with the reference and accept the first adequate result. Reuse renders; revise only a relevant visual defect, within the budget.
3. **Return.** Provide the GLB, `asset.json`, reference mapping, preview, reproducible edit code and limitations. Registration establishes dimensions. Generate new [CuACD collisions](../../references/collisions.md) from the selected metric-local visual after registration.

Read only authorized observations and current derivatives. Do not use historical assets, private CAD, legacy replacement interfaces, category-specific collision proxies or source-scene colliders.
