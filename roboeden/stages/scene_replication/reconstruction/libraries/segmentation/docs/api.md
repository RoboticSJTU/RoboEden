# Segmentation API Reference

Applies to `roboeden-segmentation` 0.2.0, Python 3.11+. Implementation entry point:
[`roboeden_segmentation.api`](../src/roboeden_segmentation/api.py). Basic inference interfaces are `initialize`, `segment`, `segment_instances`, and `SegmentationResult`; see the [Extended API](postprocess.md) for encoding reuse and standalone postprocessing.

## Data and Execution Conventions

- Image: CPU `numpy.ndarray`, uint8, `(H, W, 3)` RGB, with `H > 0`, `W > 0`. Noncontiguous arrays are accepted; inputs are not modified.
- Prompt: nonempty, non-whitespace string passed unchanged to SAM 3. Natural-language recognition quality depends on the model; no translation is performed.
- Box hint: one optional positive box `[x0, y0, x1, y1]`, a real-valued sequence or NumPy array of shape `(4,)`. All coordinates must be finite, with `0 <= x0 < x1 <= 1`, `0 <= y0 < y1 <= 1`. Coordinates refer to the current input image with top-left origin; callers normalize pixel boxes by width/height.
- Confidence threshold: finite real in `[0, 1]`; booleans and numeric strings are not accepted. SAM 3 retains instances **strictly above** the threshold.
- Inference: fixed `cuda:0`, `torch.inference_mode`, and bfloat16 autocast; no CPU fallback.
- One model is shared per process. Initialization and segmentation are mutex-protected without concurrent model-state mutation.
- Each segmentation creates fresh image/prompt state, without reusing the previous image, box, or result. Only the model and processor persist.
- No file writes, MCP/background-process startup, or automatic model downloads. Importing the package loads neither PyTorch, SAM 3, nor CUDA.
- Only one image and one text prompt are supported, not batches or multiple boxes. Optional aligned depth enables distant mask-pixel filtering.

## `initialize`

```text
initialize(*, checkpoint_path=None, config_path=None) -> None
```

Load local SAM 3 weights and create the native `Sam3Processor` in the current process.

| Parameter | Type / shape | Default | Description / constraints |
|---|---|---|---|
| `checkpoint_path` | `str` / `os.PathLike` | `None` | Override the configured weight path; `None` uses configuration. Explicit relative paths use the current working directory; `~` is supported. Must exist as a regular file. |
| `config_path` | `str` / `os.PathLike` | `None` | `None` reads packaged `package_config.toml`, a symlink to `roboeden/stages/scene_replication/reconstruction/libraries/config.toml` in source installs. Explicit paths use the current working directory. |

**Configuration contract:**

| Field | Type | Description |
|---|---|---|
| `schema_version` | integer `1` | Required; bool is rejected. |
| `segmentation.checkpoint_path` | nonempty string | Required unless the `checkpoint_path` argument is supplied; relative to the real configuration file's parent directory; `~` supported. |
| `segmentation.confidence_threshold` | finite real in `[0, 1]` | Required; shared default is `0.0`. Segmentation uses this initialization snapshot unless overridden. |
| `segmentation.max_depth_deviation_m` | finite positive real | Optional, default `0.25` m; maximum distant-depth margin relative to the selected mask's median. |

Other packages' configuration tables have no effect. Configuration must be valid TOML. Explicit weights do not bypass configuration-version or threshold checks.
Wheels contain a configuration snapshot, not weights; deployments should supply a local weight argument or deployment configuration.

**Returns:** `None`. On return the model is loaded on `cuda:0` and CUDA synchronization is complete. Image inference occurs in `segment`.
Images are not warmed up and `torch.compile` is not enabled; first segmentation may still incur CUDA kernel initialization costs.

**Idempotency:** Initialization identity uses the weights' canonical real path, device/file inode, size, and modification time.
Repeated calls with identical settings return without reconstructing the model. Different configuration files resolving to identical settings also reuse it.
Changing weights or overwriting the weight file after initialization raises `RuntimeError` and retains the current model.
Calling initialize again with the same weights can update default confidence, depth, and geometry-filter parameters without reloading.
Use `segment(confidence_threshold=...)` for a per-call threshold change; it does not alter initialization settings.

**Resources and concurrency:** The model persists until process exit; no public unload/replacement method exists. Concurrent initialization constructs only one successful model.
Use multiprocessing `spawn` and initialize in the child; do not inherit an already loaded CUDA runtime.

**Errors:**

| Type | Trigger / handling |
|---|---|
| `ValueError` | Invalid configuration version, fields, or threshold, or weight path points to a directory; correct input and retry. |
| `FileNotFoundError` / `OSError` | Missing configuration/weights, permission denial, or I/O failure. |
| `tomllib.TOMLDecodeError` | Invalid TOML configuration. |
| `RuntimeError` | Missing CUDA / native bfloat16 support, settings conflict, inherited parent runtime, or underlying CUDA/weight-loading failure. |
| `ImportError` / upstream errors | Missing/incompatible SAM 3 or runtime dependencies, or mismatched checkpoint format; check dependencies and weights. |

Failed initialization never publishes a partially completed runtime; fix the environment/configuration and call again.
Initialization preserves the caller's CUDA matmul / cuDNN TF32 settings, without leaking SAM 3 import-time global precision settings to other computation modules.
Repeated initialization with identical settings still reads valid configuration and checks weight-file metadata; it does not reread the entire checkpoint.
The active model is an in-memory snapshot and does not automatically update after configuration or on-disk weight changes.

## `segment`

```text
segment(image: np.ndarray, prompt: str, *, box_xyxy=None,
        confidence_threshold=None, depth=None, max_depth_deviation_m=None,
        K=None, pixel_center_offset=.5, geometry_filter=None) -> np.ndarray
```

Segment an image with the persistent SAM 3 model. `initialize()` must have completed first.

| Parameter | Type / shape | Default | Description / constraints |
|---|---|---|---|
| `image` | NumPy uint8 `(H, W, 3)` | Required | Nonempty RGB; BGR, file paths, PIL objects, and tensors are not accepted. Convert PIL images to RGB NumPy first. |
| `prompt` | `str` | Required | Nonempty and not whitespace-only; passed unchanged to the native text processor. |
| `box_xyxy` | real sequence `(4,)` / `None` | `None` | One normalized positive box. `None` uses text only; otherwise both text and box are passed to SAM 3. |
| `confidence_threshold` | finite real / `None` | `None` | `None` uses the initialized threshold; an explicit value applies only to this call. |
| `depth` | floating-point NumPy `(H,W)` / `None` | `None` | Aligned optical-Z depth from the same frame, in meters. Nonfinite/nonpositive values are invalid. None disables filtering. |
| `max_depth_deviation_m` | finite positive real / `None` | `None` | Requires depth. None uses the initialized margin; an explicit value applies only to this call. |

**Returns:** An independently owned, writable CPU `numpy.ndarray`, dtype `np.bool_`, shape `(H, W)`, aligned pixel-for-pixel with the input.
`True` denotes selected-instance pixels after optional depth filtering; `False` denotes other pixels. With multiple instances, only the highest-confidence instance is returned; ties select the first in upstream order.
No instance above threshold returns an all-False mask of the same size. Empty masks do not represent loading/inference errors: actual errors raise exceptions.
This interface returns no scores, other instances, or boxes; use [`segment_instances`](#segment_instances) for those. Neither interface fuses instances.

**Pipeline:** native `set_image` → `set_text_prompt` → `add_geometric_prompt` if a box is supplied → highest-scoring instance.
The box converts to normalized `[center_x, center_y, width, height]` with `label=True`.
SAM 3 resizes images to `1008 × 1008`, bilinearly restores probability masks to original size, then converts to Boolean using native `> 0.5`; this package performs no additional resampling.
A box is a positive exemplar, not a hard spatial constraint: masks may extend beyond it or identify similar objects elsewhere in the image.

With depth, compute the median `z_ref` of finite positive depths within the selected instance, removing invalid values and pixels with `depth > z_ref + allowance`; equality is retained. Even-sized samples use the mean of the middle two values. Depth statistics and optional 3D postprocessing run on CPU and return CPU arrays. No valid depth returns all False without trying the second-highest instance. Without depth, no geometry filtering runs. This rule addresses distant leakage only: it does not remove near outliers, repair majority-background contamination, or guarantee removal of neighboring borders. Targets with large true depth spans need suitable margins.

**Errors:**

| Type | Trigger / handling |
|---|---|
| `ValueError` | Invalid RGB/depth type, shape, dtype, prompt, box, or threshold; depth margin is not finite/positive, or supplied without depth. |
| `RuntimeError` | Uninitialized runtime, inherited parent runtime, GPU OOM, or underlying CUDA inference failure. |
| Upstream errors | SAM 3 errors propagate with underlying diagnostics, rather than becoming empty masks. |

**Side effects and boundaries:** Inputs are unchanged; predictions are not cached and models are not automatically initialized. GPU inference and required CPU copies finish before return.
Each call restores its specified threshold or initialization default; prior overrides/prompts do not leak.
Basic RGB, prompt, and depth validation precedes runtime checks. Geometry options also depend on initialized defaults and are validated before model inference.
Callers must not concurrently modify input arrays during a call.

See the [README](../README.md#quick-start) for a complete executable example.

## `SegmentationResult`

```text
SegmentationResult(masks: np.ndarray, scores: np.ndarray, boxes: np.ndarray,
                   diagnostics: tuple = (), reason: str = "ok")
```

Frozen dataclass returned by `segment_instances`: field assignment is frozen, array contents are not. No custom Boolean conversion is provided. Check candidate count with `len(result.scores)`, not `if result`.

| Field | Type / shape | Meaning |
|---|---|---|
| `masks` | CPU NumPy bool `(N, H, W)` | One mask per candidate passing the native confidence threshold, aligned with original pixels and optionally depth-filtered. |
| `scores` | CPU NumPy float32 `(N,)` | Native SAM 3 instance scores converted to float32; not re-estimated after depth filtering and not calibrated accuracy or spatial relations. |
| `boxes` | CPU NumPy int64 `(N, 4)` | Minimal pixel bounding box `[x0, y0, x1, y1]` of each final mask, right/bottom exclusive. For nonempty masks: `0 <= x0 < x1 <= W`, `0 <= y0 < y1 <= H`; empty masks use four zeros. |

`N` is the number of instances **strictly above** the SAM 3 threshold, not all model queries or an image batch. All three arrays correspond one-to-one in the same upstream order, without score/spatial sorting, cross-candidate merging, or deduplication. Boxes derive from masks rather than SAM 3 regressed boxes and are recomputed after filtering. Normalize output boxes by `[W, H, W, H]`; an empty mask's box cannot be fed back as a positive hint.

Returned arrays independently own their data; mutation does not affect model state, inputs, or other calls. Direct dataclass construction performs no shape/dtype validation; these guarantees apply to `segment_instances` results.

## `segment_instances`

```text
segment_instances(image: np.ndarray, prompt: str, *, box_xyxy=None,
                  confidence_threshold=None, depth=None,
                  max_depth_deviation_m=None, K=None, pixel_center_offset=.5,
                  geometry_filter=None) -> SegmentationResult
```

Segment all above-threshold candidates in one image for caller selection according to task needs. Parameter types, shapes, defaults, validation, and errors match the [`segment`](#segment) table. Explicit initialization is required. `box_xyxy` remains a positive exemplar, not a hard crop.

**Returns:** [`SegmentationResult`](#segmentationresult). No detections gives bool `(0,H,W)`, float32 `(0,)`, int64 `(0,4)`, not None. Inference faults raise rather than returning empty results.

**Depth:** Each mask independently removes nonfinite/nonpositive depths, computes its own valid optical-Z median (mean of middle two for even samples), and retains `z <= median + allowance`. Instance statistics are not shared, scores do not change, and candidates emptied by filtering are not dropped. Originally empty masks or masks without valid depth retain an all-False mask and zero box. Limitations for edge/near outliers and occlusion completion match the single-mask interface.

**Execution and cost:** Reuses the same process-local model and lock. Each call uses one `set_image`, one `set_text_prompt`, and one additional `add_geometric_prompt` if a box is supplied. More candidates do not increase image encoding or model construction count. Depth/geometry postprocessing runs on CPU per instance, and scores copy from model to CPU; time/memory grow with candidate count and resolution. Multi-instance and single-instance speed equality is not guaranteed. `segment` processes and returns only its selected instance without first copying all candidates to CPU. Predictions are not cached.

**Boundaries:** Does not read simulator state, scene configuration, or ground truth; consumes only supplied RGB, prompt, optional box, and aligned depth. No left/right or front/back binding, 3D inference, or automatic retry. Highest score does not imply the target relation is satisfied. Instances may overlap; equal scores preserve original order for explicit caller selection.

See the [README](../README.md#quick-start) for a complete example.

## Optional 3D Cleanup and Encoding Interfaces

See the [Supplementary API](postprocess.md) for K, pixel_center_offset, geometry_filter, diagnostic fields, prepare_image/segment_prepared/release_image, and filter_mask_geometry.
