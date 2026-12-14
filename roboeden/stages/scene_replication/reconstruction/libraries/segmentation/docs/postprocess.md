# RGB-D Geometry Postprocessing and Encoding Reuse

`filter_mask_geometry` works independently without model initialization. Filtering changes only the target mask, not environment obstacles. 3D filtering delegates to the established [pointcloud filtering interface](../../../../../../../runtime/libraries/pointcloud/docs/filters.md).

```python
import numpy as np
from roboeden_segmentation import filter_mask_geometry, MaskFilterOptions
from roboeden_pointcloud import OutlierOptions
mask = np.zeros((30,100), bool)
mask[10:20,10:20] = True
mask[0,99] = True
depth = np.ones(mask.shape, dtype=np.float32)
K = np.diag([100.,100.,1.])
options = MaskFilterOptions(enabled=True, spatial=OutlierOptions())
result = filter_mask_geometry(mask, depth=depth, K=K, options=options)
assert result.mask.sum() == 100
assert mask.sum() == 101
```

Signature: `filter_mask_geometry(mask, *, depth, K=None, pixel_center_offset=.5, options=None, max_depth_deviation_m=None, anchor_pixels=None)`.

- `mask`: bool `(H,W)`; `depth`: same-frame, aligned floating-point optical-axis Z in meters. Pixels without finite positive depth are always removed.
- `max_depth_deviation_m`: None disables median-margin filtering; a positive value retains `z <= median + allowance`. This standalone function's default differs from the model interface, which reads its margin from configuration.
- `options`: `MaskFilterOptions` or a flat configuration dictionary. Default `enabled=False` disables spatial filtering; `spatial` is `OutlierOptions`. Dictionaries use `enabled` plus OutlierOptions fields.
- Spatial filtering requires valid `K (3,3)`. Pixel-center offset lies in `[0,1]` and matches the camera convention used to generate depth.
- `anchor_pixels`: original-image C-order flattened pixel indices for seed mode, within image bounds.
- Returns `MaskFilterResult`: independent mask, flattened `kept_pixel_indices`, pixel `counts`, and `reason`. Reasons distinguish empty_mask, no_valid_depth, filtered_empty, unavailable/ambiguous anchors, and ok. Invalid parameters raise ValueError/TypeError.

`segment` and `segment_instances` accept `K`, `pixel_center_offset`, and `geometry_filter` keyword arguments. None uses initialized configuration; `MaskFilterOptions(False)` explicitly disables 3D filtering. Model interfaces still apply depth-margin filtering through separate `max_depth_deviation_m`. Multi-instance cleanup processes each instance independently without reordering/replacement or score changes; boxes derive from final masks. `SegmentationResult.diagnostics` contains per-instance depth/filter counts and reasons, or an empty tuple without depth. No detections gives `reason='no_detection'`.

Shared `[segmentation.geometry_filter]` configuration uses flat parameters with enabled=false by default. Per-call overrides do not change initialized configuration. CPU postprocessing supports on-demand target-mask cleanup; outputs can feed directly into attachment and grasping.

## Same-Frame Encoding

`prepare_image(rgb, *, observation_id='', camera_id='', max_cached_images=4)` returns a process-local `ImageHandle`. RGB is nonempty uint8 `(H,W,3)`. Initialize first. Multiple images may coexist while the model persists, with least-recently-used eviction and capacity set by the current prepare call.

`segment_prepared(handle, prompt, **kwargs)` returns multi-instance results with the same parameters as segment_instances. Each prompt uses an independent container while sharing image features; masks are not cached across frames. Identity fields only label images; matching labels do not automatically reuse images. Handles from old processes, evicted handles, and released handles raise ValueError.

`release_image(handle)` idempotently releases image encodings and returns whether deletion occurred; it does not unload the model.

Initializing the same weights can update default confidence, depth, and filtering configuration without model reload. Different weight identities remain rejected. Use `roboeden_segmentation.runtime.connect_or_start()` to retain the reconstruction worker across tasks; the host lifecycle is provided by the [local runtime](../../../../../../../runtime/libraries/inference_runtime/README.md).
