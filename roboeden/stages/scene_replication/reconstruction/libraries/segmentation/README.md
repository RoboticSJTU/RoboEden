# RoboEden Segmentation

`roboeden-segmentation` 0.2.0 uses the Python namespace `roboeden_segmentation` and supports Python 3.11+.
A SAM 3 image-segmentation package alongside [robot](../../../../../../runtime/libraries/robot/README.md) and [pointcloud](../../../../../../runtime/libraries/pointcloud/README.md).

Inference entry points are `initialize`, `segment`, and `segment_instances`; the result type is `SegmentationResult`. See the [Extended API](docs/postprocess.md) for encoding reuse and standalone postprocessing. After CUDA model initialization, obtain candidates using RGB, a text prompt, and an optional 2D box hint.
`segment_instances` returns all instance masks passing the threshold, corresponding model scores, and pixel boxes of the final masks in one call; it preserves model order without sorting or fusion. `segment` returns only the highest-scoring instance as one Boolean mask, or all False if no match exists. Optionally supply aligned metric depth to remove invalid-depth and clearly distant mask pixels. No morphology is performed; optional 3D filtering is described in the postprocessing interface.

## Environment and Installation

Requires an NVIDIA CUDA GPU with native bfloat16 support, PyTorch 2.7.1, and torchvision 0.22.1.
SAM 3 source uses `sam3` from the [pinned source version](../../../../../../runtime/third_party/sources.json). Weights are at `runtime/resources/models/sam3/sam3.pt`; see [Shared Models](../../../../../../runtime/resources/models/README.md) for provenance and hashes.
The package downloads neither source nor weights; wheels do not contain weights.

Install from the repository root in an environment with CUDA PyTorch:

```bash
python -m pip install -e runtime/third_party/sam3
python -m pip install -e roboeden/stages/scene_replication/reconstruction/libraries/segmentation
```

The repository's `roboeden-sapien` environment meets these runtime dependencies. SAM 3 weights use their [upstream license](https://github.com/facebookresearch/sam3/blob/main/LICENSE).

## Quick Start

Run from the repository root using the maintained RGB fixture and default reconstruction configuration. Images are RGB uint8; prompts are passed directly to SAM 3.

```python
from pathlib import Path
import numpy as np
from PIL import Image
from roboeden_segmentation import initialize, segment, segment_instances

rgb = np.array(Image.open(
    Path("roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png")
).convert("RGB"))

initialize()  # Load SAM 3 once before the call loop.
initialize()  # Reuse the same configuration without reloading.
candidates = segment_instances(rgb, "blue cube")
if len(candidates.scores):
    index = int(candidates.scores.argmax())  # Callers may also select using observations and target relations.
    selected_mask = candidates.masks[index]
    selected_box = candidates.boxes[index]  # Pixel xyxy, right/bottom exclusive.
    selected_score = float(candidates.scores[index])

mask = segment(rgb, "blue cube")  # Use when only the highest-scoring mask is needed.
hinted_mask = segment(rgb, "blue cube", box_xyxy=(0.39, 0.41, 0.47, 0.53))

assert mask.shape == rgb.shape[:2] and mask.dtype == np.bool_
assert hinted_mask.shape == rgb.shape[:2]
if mask.any():
    target_rgb = rgb[mask]  # Demonstrates consuming the mask without modifying input RGB.
else:
    target_rgb = np.empty((0, 3), dtype=np.uint8)
```

Box coordinates are normalized `[x0, y0, x1, y1]`, with top-left origin, x right, and y down.
Convert pixel boxes using `(x0 / width, y0 / height, x1 / width, y1 / height)`; other coordinate ranges such as 0–1000 are not accepted.
The box is a SAM 3 **positive exemplar** to help identify matching objects, not a hard crop that necessarily bounds the mask.

Without detections, multi-instance shapes are `(0, H, W)`, `(0,)`, `(0, 4)`. Result arrays independently own writable CPU data. Boxes are computed from returned Boolean masks, not regressed model boxes or 3D bounds. Model scores are neither spatial-relation judgments nor calibrated accuracy. Callers determine left/right or front/back using current RGB-D, camera conventions, and task goals. Each call handles one image and one prompt; multiple instances do not mean image batching.

## RGB-D Distant-Point Filtering

With aligned depth, use `segment(rgb, prompt, depth=depth)`. `depth` is a floating-point NumPy `(H,W)` array in meters, optical-axis Z. The returned mask retains only finite positive depths satisfying
`depth <= median(depth[valid_target_mask]) + max_depth_deviation_m`.
The default margin is 0.25 m; configuration or per-call parameters may override it with a finite positive value. `segment` filters after selecting the highest-scoring instance and does not switch instances. `segment_instances` computes valid-depth medians independently for each candidate, without mixing instance statistics.
If a mask has no valid target depth, it becomes all False. Multi-instance results retain that entry and original score with box `[0, 0, 0, 0]`; select usable candidates using `candidates.masks.any(axis=(1, 2))`. Without depth, RGB segmentation results remain unchanged.

This rule removes small amounts of distant-background leakage. It does not distinguish nearby borders from handles or recover occluded geometry. If incorrect background occupies over half the valid mask, the median may also be contaminated. Real target depth spans larger than the margin may be truncated; callers must choose a suitable margin.
Filtered masks can feed directly into `robot.mask_to_attachment` and `GraspGenerator.generate`; both must use the same depth image.

## Model Lifecycle and Configuration

Call `initialize()` before repeated `segment()` or `segment_instances()` calls. Segmentation before initialization raises an explicit error.
In one Python process, initialization with the same weight file and default thresholds is idempotent. Changing weights raises an error and retains the current model; request defaults may be updated for the same weights.
The model remains on `cuda:0` until process exit. Initialization and inference share a process-local mutex; concurrent thread calls queue without creating duplicate instances.
Use `spawn` for multiprocessing, initializing each process separately. GPU models are not shared across processes, and `fork` inheriting initialized state is unsupported.

Defaults come from `[segmentation]` in the [reconstruction configuration](../config.toml):

```toml
[segmentation]
checkpoint_path = "../resources/models/sam3/sam3.pt"
confidence_threshold = 0.0
max_depth_deviation_m = 0.25
```

At threshold `0.0`, all positive-score model candidates are retained (native rule: `score > threshold`); candidates may appear even when the target is absent. Highest score is not a recognition-reliability guarantee.

Relative weight paths in configuration resolve against the real configuration file's parent directory, following symlinks.
`initialize(checkpoint_path=...)` overrides the weight location; explicit relative paths use the working directory at call time.
Configuration is read during initialization. Confidence and depth margin remain initialization snapshots; individual calls may override same-named parameters.

Wheels do not include repository weights. Supply existing weights through `checkpoint_path`, or use `config_path` to provide deployment configuration with `schema_version = 1` and `[segmentation]`.

## Documentation

- [API Reference](docs/api.md): full signatures, data contracts, configuration, errors, and boundaries.
- [Development Guide](docs/development.md): native calls, resource lifecycle, dependencies, build, and validation entry points.

See [Geometry Postprocessing and Encoding](docs/postprocess.md) for 3D postprocessing, same-frame encoding reuse, and parameter examples.
