"""Optional host-side fast path for rectified RGB-D camera masks."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _load():
    try:
        project = ct.CDLL(str(Path(__file__).with_name("_roi_native.so"))).roi_project_v1
    except (OSError, AttributeError):
        return None
    project.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int]
    project.restype = ct.c_int
    return project


def workers(size):
    """Use few host threads and keep small inputs serial."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, min(6, available or 1, size // 4096))


def _projection_parameters(frame, hint, box):
    """Pack the roi_project_v1 ABI in order: inverse K, two poses, K, bounds, guard terms."""
    depth = frame.depth
    src, dst = frame.T_world_camera, hint.T_world_camera
    for matrix, n in ((frame.K, 3), (hint.K, 3), (src, 4), (dst, 4)):
        if (
            type(matrix) is not np.ndarray
            or matrix.shape != (n, n)
            or matrix.dtype not in (np.float32, np.float64)
            or not np.isfinite(matrix).all()
        ):
            return None
    bounds = np.asarray(box)
    if (
        bounds.shape != (4,)
        or bounds.dtype.kind not in "iuf"
        or bounds.dtype.itemsize > 8
        or not np.array_equal(hint.K[2], [0, 0, 1])
        or not isinstance(frame.pixel_center_offset, (float, int, np.float32, np.float64))
    ):
        return None
    h, w = hint.depth.shape
    bounds = bounds * [w, h, w, h]
    inverse = np.linalg.inv(frame.K)
    offset = frame.pixel_center_offset
    # Absolute-value bounds across the three matrix products, allowing for
    # BLAS reassociation, the perspective divide and edge comparisons.
    ray = np.abs(inverse.astype(float)) @ [depth.shape[1] + abs(offset), depth.shape[0] + abs(offset), 1]
    delta = np.abs(src[:3, :3]) @ ray + np.abs(src[:3, 3]) + np.abs(dst[:3, 3])
    scale = max(1.0, np.max(np.abs(dst[:3, :3]).T @ delta))
    gain = 1.0 + np.abs(hint.K[:2].astype(float)).sum(axis=1).max() + np.max(np.abs(bounds))
    params = np.concatenate(
        (
            inverse.ravel(),
            src.ravel(),
            dst.ravel(),
            hint.K.ravel(),
            bounds,
            [offset, scale * 128 * np.finfo(float).eps, gain],
        )
    ).astype("d")
    if not np.isfinite(params).all() or np.max(np.abs(params)) > 1e12:
        return None
    return params


def project_mask(frame, mask, hint, box):
    """Return None to use the reference projection for unsupported or ambiguous cases."""
    project = _load()
    if project is None:
        return None
    depth = frame.depth
    if (
        type(depth) is not np.ndarray
        or depth.dtype != np.float32
        or depth.ndim != 2
        or not 16384 <= depth.size <= 2**30
        or max(depth.shape) > 16384
        or type(mask) is not np.ndarray
        or mask.dtype != np.bool_
        or mask.shape != depth.shape
        or len(hint.depth.shape) != 2
    ):
        return None
    params = _projection_parameters(frame, hint, box)
    if params is None:
        return None
    depth = np.require(depth, requirements=["C", "A"])
    mask = np.ascontiguousarray(mask)
    result = np.zeros(depth.shape, dtype=bool)
    status = project(
        *depth.shape,
        depth.ctypes.data,
        mask.ctypes.data,
        params.ctypes.data,
        result.ctypes.data,
        workers(depth.size),
    )
    return result if status == 0 else None
