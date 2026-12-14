"""Optional CUDA fusion for the observation format used by the FR3 skills."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import math
import numpy as np


@lru_cache(None)
def _load():
    try:
        f = ct.CDLL(str(Path(__file__).with_name("_fusion.so"))).project
    except OSError:
        return None
    ptr = ct.c_void_p
    f.argtypes = [ptr, ptr, ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_int, ptr, ptr]
    f.restype = ct.c_int
    return f


def fused(torch, images, radius, origin):
    from .core import VoxelGrid, RGBDImage

    if not images or torch.cuda.get_device_capability(0) != (8, 9) or torch.cuda.current_device() != 0:
        return None
    project = _load()
    if project is None:
        return None
    # Restrict fused arithmetic to well-scaled, rectified cameras.
    if radius < 0.004 or origin.abs().max().item() > 8:
        return None
    calibration = []
    pixels = 0
    for frame in images:
        if not isinstance(frame, RGBDImage):
            return None
        d, c, K, T = frame.depth, frame.rgb, frame.K, frame.T_world_camera
        if not all(isinstance(a, np.ndarray) for a in (d, c, K, T)):
            return None
        if (
            d.ndim != 2
            or d.size == 0
            or d.dtype != np.float32
            or c.dtype != np.uint8
            or c.shape != (*d.shape, 3)
            or K.shape != (3, 3)
            or T.shape != (4, 4)
            or not np.isfinite(K).all()
            or not np.isfinite(T).all()
            or K[0, 0] <= 0
            or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1], atol=1.0e-8, rtol=0)
            or abs(np.linalg.det(K.astype(float))) < 1.0e-15
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1.0e-7, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1.0e-5, rtol=0)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=1.0e-5, rtol=0)
        ):
            return None
        if (
            max(d.shape) > 4096
            or min(K[0, 0], K[1, 1]) < 500
            or np.max(np.abs(K)) > 4096
            or K[0, 1] != 0
            or K[1, 0] != 0
            or not np.array_equal(K[2], [0, 0, 1])
            or np.max(np.abs(T[:3, 3])) > 8
        ):
            return None
        off = frame.pixel_center_offset
        if isinstance(off, bool) or not isinstance(off, (int, float)) or not 0 <= off <= 1:
            return None
        pixels += d.size
        calibration.append(
            np.r_[
                np.linalg.inv(K.astype(float)).ravel(),
                T[:3].ravel(),
                origin.cpu().numpy(),
                2 * radius / math.sqrt(3),
                off,
            ].astype(np.float64)
        )
    if pixels > 8000000 or pixels < 65536:
        return None
    cap = 1 << 20
    keys = torch.full((cap,), -1, device="cuda:0", dtype=torch.int64)
    vals = torch.zeros((cap, 4), device="cuda:0", dtype=torch.int32)
    error = torch.zeros(1, device="cuda:0", dtype=torch.int32)
    stream = torch.cuda.current_stream(0).cuda_stream
    for frame, cal in zip(images, calibration):
        dep = torch.from_numpy(frame.depth.copy(order="C")).cuda()
        rgb = torch.from_numpy(frame.rgb.copy(order="C")).cuda()
        if project(
            dep.data_ptr(),
            rgb.data_ptr(),
            dep.shape[1],
            dep.numel(),
            cal.ctypes.data,
            keys.data_ptr(),
            vals.data_ptr(),
            cap,
            error.data_ptr(),
            stream,
        ):
            return None
    if error.item():
        return None
    sel = (keys >= 0).nonzero().flatten()
    sorted_keys, order = torch.sort(keys[sel])
    numbers = vals[sel[order]].long()
    counts = numbers[:, 3].contiguous()
    colors = torch.round(numbers[:, :3].double() / counts[:, None]).to(torch.uint8)
    indices = torch.stack([((sorted_keys >> k) & 1048575) - 524288 for k in (40, 20, 0)], dim=1)
    return VoxelGrid(indices, colors, counts, origin.clone(), radius)
