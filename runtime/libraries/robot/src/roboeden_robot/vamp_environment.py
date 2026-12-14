"""Robot-owned lazy body-only voxel CAPT and independent payload derivatives."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import time
import numpy as np
from .observation import ObservationContext


@dataclass(frozen=True)
class _Data:
    observation: object
    context: object
    raw_pointcloud: np.ndarray
    pointcloud: np.ndarray
    point_radius: float
    voxel_radius: float
    workspace_radius: float
    query_radius_range: tuple
    body_only: bool
    metrics: dict


class VampEnvironment:
    """Read-only live base handle, or an independent fixed payload derivative.

    Robot refreshes the base handle only on prepare_vamp_environment(). Its
    context may be updated in place; retain a fork for historical geometry.
    Do not mutate its arrays, voxel tensors or context through low-level APIs.
    """
    def __init__(self, data):
        self._data = data

    @property
    def observation(self): return self._data.observation

    @property
    def context(self): return self._data.context

    @property
    def voxels(self): return self.context.voxel_grid

    @property
    def raw_pointcloud(self): return self._data.raw_pointcloud

    @property
    def pointcloud(self): return self._data.pointcloud

    @property
    def point_radius(self): return self._data.point_radius

    @property
    def query_radius_range(self): return self._data.query_radius_range

    @property
    def workspace_radius(self): return self._data.workspace_radius

    @property
    def body_only(self): return self._data.body_only

    @property
    def metrics(self): return deepcopy(self._data.metrics)

    def derive(self, attachment, *, include_attachment=True):
        """Filter payload points from an independent fork; never publish it.

        Filter at the source observation's measured pose. include_attachment
        controls payload collision geometry, independently of point removal.
        """
        if not isinstance(include_attachment, (bool, np.bool_)):
            raise TypeError('include_attachment must be boolean')
        if attachment is None: raise ValueError('A payload attachment is required')
        mp = self.observation.owner.motion_planning
        with mp._lock:
            data = self._data
            if not data.body_only: raise ValueError('Derive from a body-only base environment')
            clock = _Clock()
            context = clock.call('fork', mp.fork_context, data.context,
                                 attachment=attachment if include_attachment else None)
            keep = clock.call('attachment_filter', mp.filter_self_from_pointcloud,
                data.pointcloud, data.observation.joints, attachment=attachment,
                point_radius=data.point_radius, return_indices=True)
            grid = clock.call('voxel_selection', data.context.voxel_grid.select, keep)
            from .motion_planning.voxel_context import remove_subset
            update = clock.call('capt_delete', remove_subset, mp, context, grid, keep)
            points = data.pointcloud[keep]
            points.setflags(write=False)
            metrics = clock.metrics('derive', len(data.raw_pointcloud), len(points), update)
            metrics['body_points'] = len(data.pointcloud)
            metrics['observation_id'] = data.observation.observation_id
            return VampEnvironment(replace(data, context=context, pointcloud=points,
                                            body_only=False, metrics=metrics))


class _Clock:
    def __init__(self):
        self.started = time.perf_counter_ns()
        self.stages = {}

    @staticmethod
    def sync():
        import torch
        if torch.cuda.is_initialized(): torch.cuda.synchronize()

    def call(self, name, fn, *args, **kwargs):
        self.sync(); began = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        self.sync(); self.stages[name] = time.perf_counter_ns()-began
        return result

    def metrics(self, operation, raw_count, count, update=None):
        point = None if update is None else update.point_update
        return dict(operation=operation, raw_points=raw_count, points=count,
            removed_points=0 if point is None else point.removed_count,
            added_points=count if operation=='build' else 0 if point is None else len(point.added_ids),
            affected_leaves=0 if point is None else point.affected_leaves,
            recovered_leaves=0 if point is None else point.recovered_leaves,
            stages_ns=self.stages.copy(), total_ns=time.perf_counter_ns()-self.started)


def _same_capture(a, b):
    return (a.joints is b.joints and a.T_world_root is b.T_world_root
        and a.T_root_eef is b.T_root_eef and tuple(a.images)==tuple(b.images)
        and all(a.images[name] is b.images[name] for name in a.images))


def _workspace_rows(points, radius):
    """Inclusive spherical bound on voxel centers already in robot-root coordinates."""
    return np.flatnonzero(np.linalg.norm(points.astype(np.float64), axis=1) <= radius)


def _body_points(mp, observed, radius, voxel_radius, workspace_radius, clock):
    from roboeden_pointcloud import voxelize, to_pointcloud
    grid = clock.call('voxelize', voxelize, list(observed.images.values()),
                      voxel_radius=voxel_radius)
    transform = np.linalg.inv(observed.T_world_root)
    raw = clock.call('pointcloud', to_pointcloud, grid, T_target_world=transform)
    workspace = clock.call('workspace_filter', _workspace_rows, raw, workspace_radius)
    body_keep = clock.call('body_filter', mp.filter_self_from_pointcloud, raw[workspace], observed.joints,
                      point_radius=radius, return_indices=True)
    keep = workspace[body_keep]
    return grid, transform, raw, workspace, keep


def prepare(robot, *, context, point_radius, query_radius_range, config_path):
    from roboeden_pointcloud import get_voxel_radius
    from .motion_planning.api import _point_radius
    from .motion_planning.config import get_workspace_radius
    from .motion_planning.voxel_context import prepare as prepare_voxels
    mp = robot.motion_planning
    with mp._lock:
        clock = _Clock()
        observed = robot._observation if context is None else context
        if observed is None: raise RuntimeError('Capture an observation before preparing VAMP geometry')
        if not isinstance(observed, ObservationContext): raise TypeError('context must be ObservationContext')
        latest = robot._observation
        current = (latest is not None and observed.joints is latest.joints
            and observed.T_world_root is latest.T_world_root and observed.T_root_eef is latest.T_root_eef
            and bool(observed.images) and all(name in latest.images and image is latest.images[name]
                                             for name,image in observed.images.items()))
        if observed.owner is not robot or not current:
            raise ValueError('VAMP preparation requires this Robot latest observation context')
        radius = _point_radius(point_radius, config_path)
        voxel_radius = get_voxel_radius(config_path)
        workspace_radius = get_workspace_radius(config_path)
        native_min, native_max = mp.native.min_max_radii()
        rmin, rmax = query_radius_range if query_radius_range is not None else (native_min, native_max)
        if (not np.isfinite([rmin,rmax]).all() or not 0 < rmin <= native_min
                or not native_max <= rmax):
            raise ValueError('query_radius_range must cover all robot sphere radii')
        requested = float(rmin), float(rmax)
        saved = robot._vamp_environment
        data = None if saved is None else saved._data
        compatible = (data is not None and data.point_radius==radius and data.voxel_radius==voxel_radius
            and data.workspace_radius==workspace_radius
            and data.query_radius_range[0]<=rmin and data.query_radius_range[1]>=rmax
            and np.array_equal(data.observation.T_world_root, observed.T_world_root))
        if compatible and _same_capture(data.observation, observed):
            metrics = clock.metrics('reuse', len(data.raw_pointcloud), len(data.pointcloud))
            metrics['observation_id'] = observed.observation_id
            metrics.update({key: data.metrics[key] for key in
                ('workspace_radius_m', 'workspace_points', 'workspace_excluded_points')})
            saved._data = replace(data, metrics=metrics)
            return saved
        grid, transform, raw, workspace, keep = _body_points(
            mp, observed, radius, voxel_radius, workspace_radius, clock)
        filtered = clock.call('voxel_selection', grid.select, keep)
        points = raw[keep]
        update = None
        if compatible:
            native_context = data.context
            try:
                update = clock.call('capt_update', mp.update_voxel_context, native_context, filtered)
            except Exception:
                # An allocation/device failure can occur after native mutation.
                robot._vamp_environment = None
                raise
            operation = 'update'
            requested = data.query_radius_range
        else:
            native_context = clock.call('capt_build', prepare_voxels, mp, filtered, transform,
                dict(point_radius=radius, query_radius_range=requested), points=points)
            operation = 'build'
        raw.setflags(write=False); points.setflags(write=False)
        metrics = clock.metrics(operation, len(raw), len(points), update)
        metrics['observation_id'] = observed.observation_id
        metrics.update(workspace_radius_m=workspace_radius, workspace_points=len(workspace),
                       workspace_excluded_points=len(raw)-len(workspace))
        if data is not None and not compatible:
            metrics['rebuild_reason'] = 'root_transform_or_geometry_parameters_changed'
        next_data = _Data(observed, native_context, raw, points, radius, voxel_radius, workspace_radius,
                          requested, True, metrics)
        if saved is None: saved = VampEnvironment(next_data)
        else: saved._data = next_data
        robot._vamp_environment = saved
        return saved
