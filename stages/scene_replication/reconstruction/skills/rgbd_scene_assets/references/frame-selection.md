# Choose Frames by Purpose

| Purpose | Start with | Add another view only when |
| --- | --- | --- |
| Model shape and appearance | The object's Scene observation wrist image (`model_image` in the normalized inventory). In its absence, use a useful delivered frame. | The instance is unclear, or cropping, blur, occlusion or deformation hides a needed feature. |
| Register an instance | A same-state wrist frame with measured pose, aligned depth and a usable instance mask. Reuse the modeling mask at its original pixel coordinates if it qualifies. | Size, direction, placement or support is still unclear. A partial view is useful for the surface it actually shows. |
| Recover a joint | The delivered motion clip and its stable endpoints. | A boundary, axis or travel direction remains ambiguous. |
| Check the assembled result | A recorded view showing the relationship in question. No mask is needed for a reference/result comparison. | The current evidence does not show the feature or the intended support. |

Inspect the actual image, not just a label, score or bounding box. Keep frame ID, source/crop mapping and the reason for a replacement. Check neighboring frames when motion or distortion is suspect. Never stretch an image or mix object poses. RGB, depth and intrinsics must stay on the same pixel grid.

A single frame may serve several objects and purposes. There is no required view count, angle set, panorama, candidate sheet, exclusion list or prefilter approval. For a large batch, try a few masks before queuing more. Keep an independent diagnostic view only if one is useful and already available; do not segment extra frames to create a validation split.
