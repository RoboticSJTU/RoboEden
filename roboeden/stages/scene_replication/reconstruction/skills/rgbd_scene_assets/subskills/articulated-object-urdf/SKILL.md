---
name: rgbd-articulated-object-urdf
description: Build moving parts from recorded motion and verify physical mobility of the exported URDF.
---

# Articulated Object Reconstruction

Work on one object with its selected mesh, metric transform, authorized references and output directory. Reuse the model and placement review; no separate entry approval. A directly invoked subagent does not delegate again.

1. **Identify parts.** Infer joint type, direction and approximate travel from recorded motion. Keep one metric frame mapping.
2. **Split and complete.** In [Blender MCP](../../../../../../../services/mcps/blender/README.md), preserve the selected exterior and repair only affected regions. Complete handles, exposed walls and interiors while keeping openings. Use [modeling guidance](references/modeling.md) for part boundaries, materials and coordinates.
3. **Export.** Write a new URDF with relative resources, metric part frames and recorded parameter estimates. Generate [CuACD default](../../references/collisions.md) collisions per complete link. Use link-local outputs without reapplying visual origin/scale. Keep Stage 3 conventions; do not modify source URDFs.
4. **Review and verify.** [Preview](references/validation.md) the selected export and run the required [physical mobility check](references/mobility.md) through opening, release and closing. Direct joint positioning is for previews only. Penetration, binding, unintended stops or unsupported return motion block delivery; fix the affected geometry or dynamics.
5. **Return.** Follow [portable delivery](references/output.md). Retain one concise, reproducible review. Reuse it during assembly unless placement, obstacles or loads invalidate it.

Keep one editing owner, source versions and reproducible edit code. Reopen the saved `.blend` when a new editing session needs it. Use only authorized observations and current derivatives. Stay within the revision budget; do not add unrelated or repeated checks.
