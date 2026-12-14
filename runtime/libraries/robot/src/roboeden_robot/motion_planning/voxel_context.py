"""Explicit voxel occupancy to CAPT IDs; keep full-key bookkeeping on CUDA."""
from dataclasses import dataclass
import time
import numpy as np


@dataclass
class _VoxelState:
    grid: object
    point_ids: object
    transform: np.ndarray


@dataclass(frozen=True)
class VoxelUpdateResult:
    point_update: object
    difference_nanoseconds: int
    pointcloud_nanoseconds: int
    mapping_nanoseconds: int
    total_nanoseconds: int
    algorithm: str


def prepare(mp, voxels, transform, geometry, *, points=None):
    import torch
    from roboeden_pointcloud import VoxelGrid, to_pointcloud, voxel_difference
    from .api import PlanningContext
    if not isinstance(voxels, VoxelGrid): raise TypeError('voxels must be VoxelGrid')
    with mp._lock:
        if points is None:
            voxel_difference(voxels, voxels)
        else:
            # The internal RGB-D path already has an ordered voxel subset.
            from roboeden_pointcloud.difference import _validate
            _validate(voxels, torch)
        snapshot = voxels.clone()
        transform = np.array(np.eye(4) if transform is None else transform, dtype=np.float64, copy=True)
        points = to_pointcloud(snapshot, T_target_world=transform) if points is None else points
        transform.setflags(write=False)
        context = mp.prepare_context(pointcloud=points, updatable_pointcloud=True, **geometry)
        ids = torch.arange(len(snapshot), dtype=torch.int64, device='cuda:0')
        return PlanningContext(mp, context.environment, _VoxelState(snapshot, ids, transform),
                               _read_only_queries=context._read_only_queries)


def fork(mp, context, attachment):
    from .api import PlanningContext
    with mp._lock:
        if not isinstance(context, PlanningContext) or context.owner is not mp:
            raise ValueError('Planning context belongs to another model')
        overlay = mp._make_environment(attachment=attachment)
        native = context.environment.fork(overlay)
        state = context._voxel_state
        if state is not None:
            state = _VoxelState(state.grid.clone(), state.point_ids.clone(), state.transform)
        return PlanningContext(mp, native, state, _read_only_queries=attachment is None)


def update(mp, context, voxels):
    import torch
    from roboeden_pointcloud import VoxelGrid, to_pointcloud, voxel_difference
    from .api import PlanningContext
    began = time.perf_counter_ns()
    if not isinstance(context, PlanningContext) or context.owner is not mp:
        raise ValueError('Planning context belongs to another model')
    if context._voxel_state is None: raise ValueError('Use a context from prepare_voxel_context')
    if not isinstance(voxels, VoxelGrid): raise TypeError('voxels must be VoxelGrid')
    with mp._lock:
        state = context._voxel_state
        snapshot = voxels.clone()
        torch.cuda.synchronize()
        tick = time.perf_counter_ns()
        delta = voxel_difference(state.grid, snapshot)
        torch.cuda.synchronize()
        difference_ns = time.perf_counter_ns()-tick
        tick = time.perf_counter_ns()
        remove_ids = state.point_ids[delta.removed].cpu().numpy()
        if len(delta.added):
            points = to_pointcloud(snapshot.select(delta.added), T_target_world=state.transform)
        else:
            points = np.empty((0, 3), dtype=np.float32)
        torch.cuda.synchronize()
        pointcloud_ns = time.perf_counter_ns()-tick
        result = mp._update_pointcloud(context, remove_ids=remove_ids, add_points=points)
        tick = time.perf_counter_ns()
        if not len(delta.added) and not len(delta.removed):
            ids = state.point_ids
        else:
            ids = torch.empty(len(snapshot), dtype=torch.int64, device='cuda:0')
            ids[delta.retained_current] = state.point_ids[delta.retained_previous]
            if len(delta.added):
                ids[delta.added] = torch.as_tensor(np.array(result.added_ids, copy=True), device='cuda:0')
        torch.cuda.synchronize()
        mapping_ns = time.perf_counter_ns()-tick
        context._voxel_state.grid, context._voxel_state.point_ids = snapshot, ids
        return VoxelUpdateResult(result, difference_ns, pointcloud_ns, mapping_ns,
                                 time.perf_counter_ns()-began, delta.algorithm)

def remove_subset(mp, context, grid, keep):
    """A derived grid has an exact, sorted map to the parent, even with non-dense IDs."""
    import torch
    began = time.perf_counter_ns()
    state = context._voxel_state
    removed = np.ones(len(state.grid), dtype=np.bool_)
    removed[keep] = False
    removed_ids = state.point_ids[torch.as_tensor(np.flatnonzero(removed), device='cuda:0')].cpu().numpy()
    retained = state.point_ids[torch.as_tensor(keep,device='cuda:0')]
    result = mp._update_pointcloud(context, remove_ids=removed_ids)
    state.grid, state.point_ids = grid, retained
    return VoxelUpdateResult(result, 0, 0, 0, time.perf_counter_ns()-began, 'ordered_subset')
