"""Optional FR3 geometry kernels. A missing build keeps the existing paths."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _library():
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("_grasp_geometry.so")))
    except OSError:
        return None
    p, i, f, d = ct.c_void_p, ct.c_int, ct.c_float, ct.c_double
    lib.depth_batch.argtypes = [p, i, p, p, p, p, i, f, p, p, d, d, i, i, p]
    lib.lift_batch.argtypes = [p, i, p, p, i, p, i, p, p, p, i, i, f, f, p]
    lib.depth_batch.restype = lib.lift_batch.restype = i
    return lib


def enabled(torch):
    return (
        _library() is not None
        and torch.cuda.is_available()
        and torch.cuda.current_device() == 0
        and torch.cuda.get_device_capability(0) == (8, 9)
    )


def _bounded(a, tail):
    return (
        a.shape[1:] == tail
        and a.size < 2**30
        and a.size > 0
        and np.isfinite(a).all()
        and np.abs(a).max() <= 128
    )


def depth(poses, segments, balls, cloud, padding):
    if (
        len(poses) < 64
        or len(cloud) < 256
        or not 0 < len(balls) <= 512
        or not _bounded(poses, (4, 4))
        or not _bounded(cloud, (3,))
        or not _bounded(balls, (4,))
        or segments.shape != (3, 2, 3)
        or not _bounded(segments, (2, 3))
        or not 0 <= padding <= 0.1
        or (balls[:, 3] <= 0).any()
    ):
        return None
    import torch

    if not enabled(torch):
        return None
    # Build cell-to-sphere ranges on the host for this gripper. Outward
    # rounding covers an exact tangent that lands on a cell boundary.
    radius = balls[:, 3:4].astype(np.float64) + float(np.float32(padding))
    low, high = balls[:, :2] - radius, balls[:, :2] + radius
    origin = low.min(0)
    nx, ny = np.ceil((high.max(0) - origin) * 250).astype(int) + 1
    if nx * ny * len(balls) > 2_000_000:
        return None
    left = np.floor((low - origin) * 250 - 1.0e-8).astype(int)
    right = np.floor((high - origin) * 250 + 1.0e-8).astype(int)
    x, y = np.arange(nx)[:, None], np.arange(ny)[:, None]
    hit_x = (left[:, 0] <= x) & (x <= right[:, 0])
    hit_y = (left[:, 1] <= y) & (y <= right[:, 1])
    hit = (hit_x[:, None, :] & hit_y[None, :, :]).reshape(-1, len(balls))
    ids = np.nonzero(hit)[1].astype(np.int32)
    offsets = np.empty(len(hit) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(hit.sum(1), out=offsets[1:])
    args = [torch.as_tensor(a, device="cuda:0") for a in (poses, segments, balls, cloud, offsets, ids)]
    p, s, b, c, off, idx = [a.data_ptr() for a in args]
    out = torch.empty((len(poses), 2), device="cuda:0", dtype=torch.float32)
    status = _library().depth_batch(
        torch.cuda.current_stream().cuda_stream,
        len(poses),
        p,
        s,
        b,
        c,
        len(cloud),
        padding,
        off,
        idx,
        *origin,
        nx,
        ny,
        out.data_ptr(),
    )
    if status:
        raise RuntimeError(f"CUDA depth launch failed ({status})")
    return out.cpu().numpy().T


def lift(torch, poses, balls, radius, origin, basis, cloud, chunk, steps, limit, epsilon):
    if (
        len(poses) < 32
        or not 0 < len(balls) <= 512
        or len(poses) * len(balls) > 4_000_000
        or not 1 <= steps <= 128
        or not 0 < chunk < 2**30
        or not 0 < epsilon <= 0.01
        or not 0 < limit <= 1
        or not enabled(torch)
        or not _bounded(poses, (4, 4))
    ):
        return None
    if not ((radius > 0) & (radius <= 0.25)).all():
        return None
    # Keep the original batched matmul shapes and reduction bounds. This also
    # preserves the final short batch's rounding and the configured pose chunk.
    transforms = torch.as_tensor(poses, device="cuda:0")
    groups, slabs = [], []
    for t in transforms.split(chunk):
        c = (balls[None, :, :3] @ t[:, :3, :3].transpose(1, 2) + t[:, None, :3, 3] - origin) @ basis
        groups.append(c)
        lo = (c[..., :2] - radius[None, :, None]).amin((0, 1))
        hi = (c[..., :2] + radius[None, :, None]).amax((0, 1))
        slabs.append(torch.cat((lo, hi)))
    centers, bounds = torch.cat(groups), torch.stack(slabs)
    cloud, radius = cloud.contiguous(), radius.contiguous()
    heads = torch.full((512 * 512,), -1, device="cuda:0", dtype=torch.int32)
    links = torch.empty(len(cloud), device="cuda:0", dtype=torch.int32)
    result = torch.empty((len(poses), 2), device="cuda:0", dtype=torch.float32)
    status = _library().lift_batch(
        torch.cuda.current_stream().cuda_stream,
        len(poses),
        centers.data_ptr(),
        radius.data_ptr(),
        len(radius),
        cloud.data_ptr(),
        len(cloud),
        heads.data_ptr(),
        links.data_ptr(),
        bounds.data_ptr(),
        chunk,
        steps,
        limit,
        epsilon,
        result.data_ptr(),
    )
    if status:
        raise RuntimeError(f"CUDA lift launch failed ({status})")
    return result.cpu().numpy().T
