# Action Skill Usage Experience

## Bounding boxes are required

Every target-based robot action requires a nonempty `target_hints` list; placement requires a nonempty `destination_hints` list. Descriptions alone cannot localize anything. Use current returned camera images, one normalized `[x_min, y_min, x_max, y_max]` box per camera at most. All boxes in one call must refer to the same target. Do not reuse wrist-image coordinates after motion.

## grasp_with_vertical_lift (pick)

Provide a tight bounding box around the complete object in `target_hints`, excluding neighboring objects where possible. Depth geometry removes the support plane and selects a cluster. If the box is ambiguous, tighten it or choose another current camera. Keep the whole object in the box, not only its intended contact patch. The initial geometry supports lift and automatic return collision planning.

## place_on_horizontal_surface (place)

Provide a bounding box for the allowed placement region in `destination_hints`; `destination` is only an optional label. Box the interior support area of a plate rather than nearby tabletop. The whole object's footprint needs room, not just its center. After automatic return, the skill refines held geometry using usable local depth, or retains grasp-time geometry propagated with the gripper when that depth is absent or ambiguous. An estimated-geometry note alone is not a reason to retry or move the camera. Inspect returned images for empty grasps or slipping; motion completion alone does not prove holding.

## grasp_mug_rim_with_vertical_lift (pick upright mug)

Use for an upright open mug with an accessible rim: the skill deliberately pinches one wall between an inner and outer finger before lifting. Include the whole mug and handle in `target_hints`, not a cropped contact patch. Inspect the returned mug attitude; successful motion alone does not prove a rigid grasp.

## view_localized_target

Provide current-image `target_hints` for the object whose depth-localized geometry should guide wrist-camera motion. Inspect the new images and re-box before the next action.
