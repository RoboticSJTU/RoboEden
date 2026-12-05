"""Exact CUDA set differences over integer voxel coordinates; no floating match."""
from dataclasses import dataclass
from .core import VoxelGrid, _torch
from .keys import pack_indices


@dataclass(frozen=True)
class VoxelDelta:
    """CUDA int64 rows into the previous/current lexicographically ordered grids."""
    removed: object
    added: object
    retained_previous: object
    retained_current: object
    algorithm: str


def _validate(grid, torch):
    if not isinstance(grid, VoxelGrid): raise TypeError('Expected VoxelGrid')
    keys = grid.indices
    if (keys.device.type != 'cuda' or keys.device.index != 0 or keys.dtype != torch.int64
            or keys.ndim != 2 or keys.shape[1] != 3):
        raise ValueError('Voxel indices must be CUDA:0 int64 (N,3)')
    if len(keys) > 1:
        a, b = keys[:-1], keys[1:]
        ordered = (a[:, 0] < b[:, 0]) | ((a[:, 0] == b[:, 0]) & (
            (a[:, 1] < b[:, 1]) | ((a[:, 1] == b[:, 1]) & (a[:, 2] < b[:, 2]))))
        if not ordered.all(): raise ValueError('Voxel indices must be unique and lexicographically sorted')


def voxel_difference(previous, current) -> VoxelDelta:
    """Compare occupancy on CUDA; colors/count changes do not change geometry.

    Grids must use exactly the same world origin and voxel radius. Normal
    spatial ranges use collision-free mixed-radix int64 keys and searchsorted.
    Ranges that cannot fit int64 use exact three-axis stable GPU sorting.
    Nothing is copied to CPU except six scalar integer range bounds.
    """
    torch = _torch()
    with torch.no_grad():
        _validate(previous, torch); _validate(current, torch)
        if previous.voxel_radius != current.voxel_radius or not torch.equal(previous.origin, current.origin):
            raise ValueError('Voxel grids must have the same origin and voxel radius')
        old, new = previous.indices, current.indices
        empty = torch.empty(0, dtype=torch.int64, device='cuda:0')
        if not len(old):
            return VoxelDelta(empty, torch.arange(len(new), device='cuda:0'), empty, empty, 'empty')
        if not len(new):
            return VoxelDelta(torch.arange(len(old), device='cuda:0'), empty, empty, empty, 'empty')
        packed = pack_indices(torch, old, new)
        if packed is not None:
            (old_keys,new_keys), _, _ = packed
            positions = torch.searchsorted(new_keys, old_keys)
            found = (positions < len(new)) & (new_keys[positions.clamp_max(len(new)-1)] == old_keys)
            retained_old = found.nonzero().flatten()
            retained_new = positions[found]
            algorithm = 'packed_int64_searchsorted'
        else:
            # Stable lexicographic sort is exact even for extreme signed keys.
            keys = torch.cat((old, new))
            order = torch.arange(len(keys), device='cuda:0')
            for axis in (2, 1, 0):
                order = order[torch.argsort(keys[order, axis], stable=True)]
            sorted_keys = keys[order]
            equal = (sorted_keys[1:] == sorted_keys[:-1]).all(dim=1)
            left, right = order[:-1][equal], order[1:][equal]
            retained_old, retained_new = torch.minimum(left, right), torch.maximum(left, right)-len(old)
            by_old = torch.argsort(retained_old)
            retained_old, retained_new = retained_old[by_old], retained_new[by_old]
            algorithm = 'lexicographic_gpu_sort'
        removed = torch.ones(len(old), dtype=torch.bool, device='cuda:0')
        added = torch.ones(len(new), dtype=torch.bool, device='cuda:0')
        removed[retained_old] = False; added[retained_new] = False
        return VoxelDelta(removed.nonzero().flatten(), added.nonzero().flatten(),
                          retained_old, retained_new, algorithm)
