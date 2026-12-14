---
name: rgbd-scene-validation
description: Review exported scene previews and package the selected assets for Stage 3.
---

# Scene Preview and Delivery

1. **Review exports together.** Follow the [preview interface](../../references/validation.md). Compare with the recording: direction and features first, then approximate layout, support, openings and part relationships. Verify [tabletop stability](../../references/validation.md#tabletop-stability) for the final collision geometry; inspect the underside for any part below the intended support and confirm stable rest under gravity where applicable. Render only changed or missing views. Use SAM3 only for uncertain recognition.
2. **Verify articulation.** Reuse or complete the [physical mobility check](../articulated-object-urdf/references/mobility.md) for the actual export, including relevant assembled obstacles and loads. Directly positioned previews are not motion evidence. Confirm post-release behavior under the delivered joint settings, not an active diagnostic drive. Initial penetration, binding, unintended mid-stroke stops and unsupported self-motion block delivery.
3. **Repair only relevant defects.** Use [Blender MCP](../../../../../../../services/mcps/blender/README.md) within the revision budget. Regenerate [CuACD collisions](../../references/collisions.md) only for affected metric-local assets or links. Do not modify source scenes or robot colliders.
4. **Package once.** Include selected visuals, collisions, textures and URDFs with relative references, `scene.json`, loader and concise runtime instructions. Preserve the bundle schema, base-frame mapping, robot config and loader APIs. Check dependency closure and portable loading once; identical copied assets need no new review.

Record the assembled decision once, with object-specific exceptions, approximations and physical evidence outside the bundle. At final delivery, report useful reference/result previews, changes, limitations and reproduction steps. Do not add generic connectivity, cavity-probe or repeated tests. Clean only inspected, unreferenced temporary files.
