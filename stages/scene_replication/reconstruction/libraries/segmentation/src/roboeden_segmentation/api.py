"""Thin adapter over SAM 3's image processor; one model per Python process."""
from dataclasses import dataclass, replace
from importlib.resources import files
from numbers import Real
import math
import os
from pathlib import Path
from threading import RLock
from collections import OrderedDict
import uuid
from .postprocess import MaskFilterOptions, filter_mask_geometry
import tomllib

import numpy as np


@dataclass(frozen=True)
class SegmentationResult:
    """Owned CPU arrays in upstream instance order, without instance merging.

    masks: bool (N, H, W), scores: float32 (N,), boxes: int64 (N, 4).
    Boxes enclose the returned masks in pixel xyxy coordinates with exclusive
    upper bounds. Empty masks have [0, 0, 0, 0] boxes and retain their scores.
    Frozen fields do not make the arrays themselves immutable.
    """

    masks: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray
    diagnostics: tuple = ()
    reason: str = "ok"


@dataclass(frozen=True)
class _Runtime:
    identity: tuple
    processor: object
    threshold: float
    max_depth_deviation_m: float
    pid: int
    geometry_filter: MaskFilterOptions = MaskFilterOptions()


_runtime = None
_lock = RLock()
_prepared = OrderedDict()


def _threshold(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("confidence_threshold must be a finite number in [0, 1]")
    return float(value)


def _settings(checkpoint_path, config_path):
    source = (Path(config_path) if config_path is not None else
              Path(str(files(__package__).joinpath("package_config.toml")))).resolve()
    config = tomllib.loads(source.read_text(encoding="utf-8"))
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported packages config schema_version; expected 1")
    section = config.get("segmentation")
    if not isinstance(section, dict) or "confidence_threshold" not in section:
        raise ValueError("Missing segmentation.confidence_threshold in packages config")
    threshold = _threshold(section["confidence_threshold"])
    if checkpoint_path is None:
        value = section.get("checkpoint_path")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("segmentation.checkpoint_path must be a nonempty path")
        checkpoint = Path(value).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = source.parent / checkpoint
    else:
        checkpoint = Path(checkpoint_path).expanduser()
    checkpoint = checkpoint.resolve(strict=True)
    if not checkpoint.is_file():
        raise ValueError("SAM 3 checkpoint must be a regular file")
    stat = checkpoint.stat()
    deviation = section.get("max_depth_deviation_m", 0.25)
    if (isinstance(deviation, bool) or not isinstance(deviation, Real)
            or not math.isfinite(deviation) or deviation <= 0):
        raise ValueError("segmentation.max_depth_deviation_m must be finite and positive")
    deviation = float(deviation)
    identity = (str(checkpoint), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return checkpoint, threshold, deviation, identity


def _check_process():
    if _runtime is not None and _runtime.pid != os.getpid():
        raise RuntimeError("SAM 3 runtime cannot be inherited through fork; use a spawn process and initialize there")


def initialize(*, checkpoint_path=None, config_path=None) -> None:
    """Load SAM 3 once on cuda:0. Repeating the same initialization is a no-op.

    Relative config checkpoint paths use the config directory; an explicit
    checkpoint_path uses the current working directory. A live runtime cannot
    be replaced with different weights. Request defaults can be updated without reloading.
    """
    global _runtime
    _check_process()
    checkpoint, threshold, deviation, identity = _settings(checkpoint_path, config_path)
    with _lock:
        if _runtime is not None:
            if _runtime.identity != identity:
                raise RuntimeError("SAM 3 is already initialized with different settings; use a new process to change them")
            options = _filter_settings(config_path)
            if (_runtime.threshold, _runtime.max_depth_deviation_m, _runtime.geometry_filter) != (threshold, deviation, options):
                _runtime = replace(_runtime, threshold=threshold, max_depth_deviation_m=deviation, geometry_filter=options)
            return

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("SAM 3 segmentation requires a CUDA GPU with native bfloat16 support")
        # SAM 3's import enables global TF32. Preserve the caller's numerical
        # policy so initializing vision does not reduce robot FK/IK accuracy.
        matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            with torch.cuda.device(0):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError("SAM 3 segmentation requires a CUDA GPU with native bfloat16 support")
                model = build_sam3_image_model(
                    checkpoint_path=str(checkpoint), load_from_HF=False,
                    # The builder moves weights only for the literal "cuda".
                    device="cuda", eval_mode=True, compile=False,
                )
                processor = Sam3Processor(model, device="cuda:0", confidence_threshold=threshold)
                torch.cuda.synchronize(0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
        _runtime = _Runtime(identity, processor, threshold, deviation, os.getpid(), _filter_settings(config_path))


def segment(image: np.ndarray, prompt: str, *, box_xyxy=None,
            confidence_threshold=None, depth=None, max_depth_deviation_m=None,
            K=None, pixel_center_offset=.5, geometry_filter=None) -> np.ndarray:
    """Return the highest-confidence SAM 3 instance as an owned bool (H, W) mask.

    image is uint8 RGB (H, W, 3). box_xyxy is an optional normalized positive
    exemplar [x0, y0, x1, y1], not a hard crop. No match returns all False.
    Optional aligned optical-Z depth is in meters. Pixels with invalid depth or
    depth above the selected mask's valid median plus the configured allowance
    are removed. RGB-only calls do not filter depth.
    initialize() must have completed in this process before calling segment().
    """
    result = _predict(image, prompt, box_xyxy=box_xyxy,
                      confidence_threshold=confidence_threshold, depth=depth,
                      max_depth_deviation_m=max_depth_deviation_m, best_only=True, K=K, pixel_center_offset=pixel_center_offset, geometry_filter=geometry_filter)
    if not len(result.scores):
        return np.zeros(image.shape[:2], dtype=np.bool_)
    return result.masks[0].copy()


def segment_instances(image: np.ndarray, prompt: str, *, box_xyxy=None,
                      confidence_threshold=None, depth=None,
                      max_depth_deviation_m=None, K=None, pixel_center_offset=.5, geometry_filter=None) -> SegmentationResult:
    """Return all above-threshold instances, their native scores and mask boxes.

    Inputs and model lifecycle match segment(). Results preserve native order;
    they are not score- or spatially sorted. Optional depth filtering is applied
    independently per instance, without dropping empty masks or changing scores.
    No detections return shapes (0, H, W), (0,), (0, 4).
    """
    return _predict(image, prompt, box_xyxy=box_xyxy,
                    confidence_threshold=confidence_threshold, depth=depth,
                    max_depth_deviation_m=max_depth_deviation_m, best_only=False, K=K, pixel_center_offset=pixel_center_offset, geometry_filter=geometry_filter)


def _predict(image, prompt, *, box_xyxy, confidence_threshold, depth,
             max_depth_deviation_m, best_only, K=None, pixel_center_offset=.5, geometry_filter=None):
    if not isinstance(image, ImageHandle) and (not isinstance(image, np.ndarray) or image.dtype != np.uint8):
        raise ValueError("image must be a uint8 NumPy RGB array with shape (H, W, 3)")
    if len(image.shape) != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError("image must have nonempty shape (H, W, 3)")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    if depth is not None:
        if (not isinstance(depth, np.ndarray) or depth.shape != image.shape[:2]
                or depth.dtype.kind != "f"):
            raise ValueError("depth must be a floating NumPy array (H, W) aligned with image, in meters")
    if max_depth_deviation_m is not None:
        if depth is None:
            raise ValueError("max_depth_deviation_m requires depth")
        if (isinstance(max_depth_deviation_m, bool) or not isinstance(max_depth_deviation_m, Real)
                or not math.isfinite(max_depth_deviation_m) or max_depth_deviation_m <= 0):
            raise ValueError("max_depth_deviation_m must be finite and positive")
    box = None
    if box_xyxy is not None:
        raw = np.asarray(box_xyxy)
        if raw.shape != (4,) or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
            raise ValueError("box_xyxy must contain four finite normalized numbers")
        x0, y0, x1, y1 = raw.astype(np.float64)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("box_xyxy must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        box = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
    threshold = None if confidence_threshold is None else _threshold(confidence_threshold)
    _check_process()
    with _lock:
        if _runtime is None:
            raise RuntimeError("Call roboeden_segmentation.initialize() before segment()")
        opts = _runtime.geometry_filter if geometry_filter is None else MaskFilterOptions.from_mapping(geometry_filter)
        if opts.enabled:
            if depth is None:
                raise ValueError('geometry_filter requires depth and K')
            # Validate calibration even when inference would return no detections.
            filter_mask_geometry(np.zeros(image.shape[:2], bool), depth=depth, K=K,
                                 pixel_center_offset=pixel_center_offset, options=opts)
        import torch
        from PIL import Image

        processor = _runtime.processor
        processor.set_confidence_threshold(_runtime.threshold if threshold is None else threshold)
        with torch.cuda.device(0), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if isinstance(image, ImageHandle):
                if image.runtime_id != id(_runtime.processor) or image.pid != os.getpid() or image.token not in _prepared:
                    raise ValueError("Image handle expired, released, or belongs to another runtime")
                _prepared.move_to_end(image.token)
                state = _copy_containers(_prepared[image.token])
            else:
                state = processor.set_image(Image.fromarray(image))
            result = processor.set_text_prompt(state=state, prompt=prompt)
            if box is not None:
                result = processor.add_geometric_prompt(box=box, label=True, state=state)
            if result["scores"].numel() == 0:
                # Complete the GPU work even when no D2H copy would synchronize it.
                torch.cuda.synchronize(0)
                return SegmentationResult(
                    masks=np.empty((0, *image.shape[:2]), dtype=np.bool_),
                    scores=np.empty((0,), dtype=np.float32),
                    boxes=np.empty((0, 4), dtype=np.int64), reason="no_detection",
                )
            scores = result["scores"]
            masks = result["masks"]
            if best_only:
                # Select before depth filtering, preserving segment() semantics
                # without copying every candidate to the CPU.
                index = scores.argmax().reshape(1)
                scores = scores[index]
                masks = masks[index]
            masks = masks.reshape(-1, *image.shape[:2]).bool().clone()
            arrays = masks.detach().cpu().numpy().astype(np.bool_, copy=True)
            diagnostics = []
            if depth is not None:
                allowance = _runtime.max_depth_deviation_m if max_depth_deviation_m is None else max_depth_deviation_m
                for i, mask in enumerate(arrays):
                    filtered = filter_mask_geometry(mask, depth=depth, K=K, pixel_center_offset=pixel_center_offset,
                        options=opts, max_depth_deviation_m=allowance)
                    arrays[i] = filtered.mask
                    diagnostics.append(dict(filtered.counts, reason=filtered.reason))
            boxes = np.zeros((len(arrays), 4), dtype=np.int64)
            for i, mask in enumerate(arrays):
                y, x = np.nonzero(mask)
                if len(x): boxes[i] = [x.min(), y.min(), x.max()+1, y.max()+1]
            return SegmentationResult(arrays, scores.detach().to(dtype=torch.float32).cpu().numpy().copy(),
                                      boxes, tuple(diagnostics))


def _filter_settings(config_path):
    source = Path(config_path) if config_path is not None else Path(str(files(__package__).joinpath('package_config.toml')))
    return MaskFilterOptions.from_mapping(tomllib.loads(source.read_text())['segmentation'].get('geometry_filter'))


@dataclass(frozen=True)
class ImageHandle:
    token: str
    shape: tuple
    pid: int
    runtime_id: int
    observation_id: str
    camera_id: str


def _copy_containers(value):
    # Image feature tensors are read-only in upstream grounding. Text updates
    # mutate dictionaries and prompts, so share tensors but not containers.
    if isinstance(value, dict): return {k: _copy_containers(v) for k, v in value.items()}
    if isinstance(value, list): return [_copy_containers(v) for v in value]
    if isinstance(value, tuple): return tuple(_copy_containers(v) for v in value)
    return value


def prepare_image(image, *, observation_id='', camera_id='', max_cached_images=4):
    """Encode once; bounded process-local LRU. Evicted handles fail explicitly."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError('image must be nonempty uint8 RGB (H,W,3)')
    if type(max_cached_images) is not int or max_cached_images < 1: raise ValueError('max_cached_images must be positive integer')
    _check_process()
    with _lock:
        if _runtime is None: raise RuntimeError('Call initialize before prepare_image')
        import torch
        from PIL import Image
        with torch.cuda.device(0), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = _runtime.processor.set_image(Image.fromarray(image))
        handle = ImageHandle(uuid.uuid4().hex, image.shape, os.getpid(), id(_runtime.processor), str(observation_id), str(camera_id))
        _prepared[handle.token] = state
        while len(_prepared) > max_cached_images: _prepared.popitem(last=False)
        return handle


def segment_prepared(handle, prompt, **kwargs):
    """Multi-instance segmentation from a prepared image; fresh prompt per call."""
    if not isinstance(handle, ImageHandle): raise TypeError('handle must be ImageHandle')
    return segment_instances(handle, prompt, **kwargs)


def release_image(handle):
    """Release an encoding only. Model weights remain loaded. Idempotent."""
    if not isinstance(handle, ImageHandle): raise TypeError('handle must be ImageHandle')
    with _lock:
        return _prepared.pop(handle.token, None) is not None
