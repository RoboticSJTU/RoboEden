"""GPU projection and reduction over calibrated RGB-D observations."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from .config import _radius, get_voxel_radius
from .keys import pack_indices

if TYPE_CHECKING:
    import torch


def _torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Point-cloud fusion requires CUDA; CPU fallback is disabled")
    return torch


def _tensor(value, torch, *, dtype=None):
    # Copy read-only/non-contiguous NumPy inputs rather than aliasing host memory.
    if isinstance(value, np.ndarray):
        value = np.array(value, copy=True, order="C")
    return torch.as_tensor(value, device="cuda:0", dtype=dtype).detach()


def _rigid(value, torch, name):
    if isinstance(value, np.ndarray) and value.shape == (4,4):
        a = np.asarray(value,dtype=np.float64)
        if (np.isfinite(a).all() and np.allclose(a[3], [0,0,0,1], rtol=0, atol=1e-7)
            and np.allclose(a[:3,:3].T @ a[:3,:3], np.eye(3), rtol=0, atol=1e-5)
            and abs(np.linalg.det(a[:3,:3])-1.) <= 1e-5):
            return _tensor(a, torch, dtype=torch.float64)
    matrix = _tensor(value, torch, dtype=torch.float64)
    if (matrix.shape != (4, 4) or not torch.isfinite(matrix).all()
            or not torch.allclose(matrix[3], matrix.new_tensor([0, 0, 0, 1]), atol=1e-7, rtol=0)
            or not torch.allclose(matrix[:3, :3].T @ matrix[:3, :3],
                                  torch.eye(3, device="cuda:0", dtype=torch.float64), atol=1e-5, rtol=0)
            or not torch.isclose(torch.linalg.det(matrix[:3, :3]), matrix.new_tensor(1), atol=1e-5, rtol=0)):
        raise ValueError(f"{name} must be a finite rigid 4 x 4 transform")
    return matrix


@dataclass(frozen=True)
class RGBDImage:
    """Aligned uint8 RGB, optical-Z depth in metres and camera calibration."""
    rgb: object
    depth: object
    K: object
    T_world_camera: object
    pixel_center_offset: float = 0.5


@dataclass(frozen=True)
class VoxelGrid:
    """Sparse occupied cells; tensors reside on cuda:0. Obtain via voxelize()."""
    indices: torch.Tensor
    colors: torch.Tensor
    counts: torch.Tensor
    origin: torch.Tensor
    voxel_radius: float

    @property
    def voxel_size(self) -> float:
        return 2 * self.voxel_radius / math.sqrt(3)

    @property
    def centers(self) -> torch.Tensor:
        return self.origin + (self.indices.to(dtype=self.origin.dtype) + 0.5) * self.voxel_size

    @property
    def device(self) -> str:
        return str(self.indices.device)

    def __len__(self) -> int:
        return len(self.indices)

    def select(self, rows) -> VoxelGrid:
        """Copy an ordered subset on CUDA, preserving integer voxel identity."""
        torch = _torch()
        rows = _tensor(rows, torch)
        if rows.ndim != 1:
            raise ValueError('rows must be a one-dimensional mask or ordered row indices')
        if rows.dtype == torch.bool:
            if len(rows) != len(self): raise ValueError('Mask length must match voxel count')
            rows = rows.nonzero().flatten()
        elif rows.numel() == 0:
            rows = rows.to(torch.int64)
        elif rows.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError('rows must contain integer indices')
        rows = rows.to(torch.int64)
        if (torch.any(rows < 0) or torch.any(rows >= len(self))
                or torch.any(rows[1:] <= rows[:-1])):
            raise ValueError('rows must be strictly increasing valid row indices')
        return VoxelGrid(self.indices[rows], self.colors[rows], self.counts[rows],
                         self.origin.clone(), self.voxel_radius)

    def clone(self) -> VoxelGrid:
        """Own an independent CUDA snapshot of all grid data."""
        return VoxelGrid(self.indices.clone(), self.colors.clone(), self.counts.clone(),
                         self.origin.clone(), self.voxel_radius)


def _project(image, torch, *, depth_only=False):
    if not isinstance(image, RGBDImage):
        raise TypeError("images must contain RGBDImage objects")
    rgb = image.rgb if depth_only and isinstance(image.rgb, np.ndarray) else _tensor(image.rgb, torch)
    depth = _tensor(image.depth, torch)
    if depth.ndim != 2 or not torch.is_floating_point(depth) or min(depth.shape) == 0:
        raise ValueError("depth must be a nonempty floating H x W optical-Z image, in metres")
    if rgb.shape != (*depth.shape, 3) or rgb.dtype not in (torch.uint8, np.uint8):
        raise ValueError("rgb must be aligned uint8 H x W x 3 RGB")
    K = _tensor(image.K, torch, dtype=torch.float64)
    if (K.shape != (3, 3) or not torch.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not torch.allclose(K[2], K.new_tensor([0, 0, 1]), atol=1e-8, rtol=0)
            or torch.abs(torch.linalg.det(K)) < 1e-15):
        raise ValueError("K must be finite nonsingular pinhole intrinsics with positive focal lengths")
    T = _rigid(image.T_world_camera, torch, "T_world_camera")
    offset = image.pixel_center_offset
    if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(offset) or not 0 <= offset <= 1:
        raise ValueError("pixel_center_offset must be a finite number in [0,1]")
    valid = torch.isfinite(depth) & (depth > 0)
    y, x = torch.where(valid)
    pixels = torch.stack((x.to(torch.float64) + offset, y.to(torch.float64) + offset,
                          torch.ones_like(x, dtype=torch.float64)), dim=1)
    rays = pixels @ torch.linalg.inv(K).T
    points = rays * (depth[valid].to(torch.float64) / rays[:, 2])[:, None]
    points = points @ T[:3, :3].T + T[:3, 3]
    if not torch.isfinite(points).all():
        raise ValueError("Backprojected coordinates are not finite")
    return points, valid if depth_only else rgb[valid]


def _occupied_cells(cells, torch):
    packed = pack_indices(torch, cells) if len(cells) else None
    if packed is None:
        indices, inverse, counts = torch.unique(cells, dim=0, sorted=True, return_inverse=True, return_counts=True)
    else:
        encoded, lower, extents = packed
        keys, inverse, counts = torch.unique(encoded[0], sorted=True, return_inverse=True, return_counts=True)
        z = torch.remainder(keys, extents[2])
        xy = torch.div(keys, extents[2], rounding_mode='floor')
        y = torch.remainder(xy, extents[1])
        x = torch.div(xy, extents[1], rounding_mode='floor')
        indices = torch.stack((x,y,z),dim=1)+lower
    return indices, inverse, counts


def masked_pointclouds(image, mask, *, voxel_radius):
    """Uncolored world voxel centers for the scene and target from one depth projection."""
    radius = _radius(voxel_radius)
    torch = _torch()
    with torch.no_grad():
        points, valid = _project(image, torch, depth_only=True)
        mask = _tensor(mask, torch)
        if mask.shape != valid.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be bool H x W aligned with depth")
        size = 2 * radius / math.sqrt(3)
        scaled = points / size
        if not torch.isfinite(scaled).all() or torch.any(torch.abs(scaled) >= 2**52):
            raise ValueError("Coordinates exceed the supported voxel index precision")
        cells = torch.floor(scaled).to(torch.int64)
        indices, inverse, _ = _occupied_cells(cells, torch)
        # A target cell is occupied if ANY masked valid-depth sample lands
        # there. Never classify a cell from only its representative pixel.
        target = torch.unique(inverse[mask[valid]], sorted=True)
        centers = ((indices.to(torch.float64) + .5) * size).float()
        if not torch.isfinite(centers).all():
            raise ValueError("Voxel centers cannot be represented as finite float32 coordinates")
        return centers.cpu().numpy(), centers[target].cpu().numpy()


def voxelize(images, *, voxel_radius=None, origin=(0.0, 0.0, 0.0), config_path=None) -> VoxelGrid:
    """Fuse equally weighted RGB-D samples into colored occupied cells on CUDA."""
    radius = get_voxel_radius(config_path) if voxel_radius is None else _radius(voxel_radius)
    torch = _torch()
    with torch.no_grad():
        origin = _tensor(origin, torch, dtype=torch.float64)
        if origin.shape != (3,) or not torch.isfinite(origin).all():
            raise ValueError("origin must be a finite world-frame 3-vector")
        from .fused import fused
        images=list(images)
        result=fused(torch,images,radius,origin)
        if result is not None:return result
        points, colors = [], []
        for image in images:
            p, c = _project(image, torch)
            points.append(p); colors.append(c)
        if not points:
            points = torch.empty((0, 3), device="cuda:0", dtype=torch.float64)
            colors = torch.empty((0, 3), device="cuda:0", dtype=torch.uint8)
        else:
            points, colors = torch.cat(points), torch.cat(colors)
        scaled = (points - origin) / (2 * radius / math.sqrt(3))
        if not torch.isfinite(scaled).all() or torch.any(torch.abs(scaled) >= 2**52):
            raise ValueError("Coordinates exceed the supported voxel index precision")
        cells = torch.floor(scaled).to(torch.int64)
        indices, inverse, counts = _occupied_cells(cells, torch)
        sums = torch.zeros((len(indices), 3), device="cuda:0", dtype=torch.float64)
        sums.index_add_(0, inverse, colors.to(torch.float64))
        colors = torch.round(sums / counts[:, None]).clamp(0, 255).to(torch.uint8)
        return VoxelGrid(indices, colors, counts, origin.clone(), radius)


def to_pointcloud(voxels: VoxelGrid, *, T_target_world=None) -> np.ndarray:
    """One uncolored float32 center per occupied cell, ready for VAMP input."""
    if not isinstance(voxels, VoxelGrid):
        raise TypeError("voxels must be a VoxelGrid from voxelize()")
    torch = _torch()
    with torch.no_grad():
        points = voxels.centers
        if T_target_world is not None:
            T = _rigid(T_target_world, torch, "T_target_world")
            points = points @ T[:3, :3].T + T[:3, 3]
        result = points.to(dtype=torch.float32)
        if not torch.isfinite(result).all():
            raise ValueError("Voxel centers cannot be represented as finite float32 coordinates")
        return result.cpu().numpy().copy()
