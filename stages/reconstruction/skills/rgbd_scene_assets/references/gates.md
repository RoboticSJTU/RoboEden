# Review the Export, Not the Process

Accept an export that preserves identity, direction, key features and usable shape. Minor texture differences and rough hidden surfaces do not justify a revision. Use recorded RGB and the actual export; scores, bounds and file existence do not establish usability.

## Model Adjustments Before and After Registration

| Defect | Action |
| --- | --- |
| Whole object has the wrong size or proportions | Adjust native-axis scale during registration. |
| A handle, panel, interior or boundary is wrong | Edit that region in Blender MCP. Compare the changed export with the recording and accepted model. Keep unaffected silhouettes, materials and openings. |
| The mesh is broadly unusable | Switch to backup modeling when local repair cannot recover it. Record why. |
| Only the collider is wrong | Repair the collision resource, not the accepted visual. Recheck affected contacts and motion. |

Pass the selected mesh, metric transform and motion references directly to articulation work. Do not repeat registration approval. Keep the source, reproducible edits, selected export and a short decision; reuse that evidence in the assembly. Do not add topology, watertightness, cavity-probe or generic connectivity tests. Retain [tabletop stability](validation.md#tabletop-stability) and [physical mobility](../subskills/articulated-object-urdf/references/mobility.md) checks for the delivered assets.
