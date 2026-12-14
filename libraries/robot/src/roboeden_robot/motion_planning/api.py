"""Root-frame VAMP planning and CUDA PyTorch Kinematics API."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from numbers import Real
from pathlib import Path
import threading
import time
import tomllib
from collections.abc import Mapping

import numpy as np
from .config import get_point_radius

from ..config import ModelSpec
from ..registry import RobotRegistry
from .ik_collision import CollisionIKResult
from .ik_track import IKTrackResult

_LOCKS: dict[tuple[str, str], threading.RLock] = {}
_IMPORT_LOCK = threading.RLock()


def _point_radius(value, config_path):
    if value is None:
        return get_point_radius(config_path)
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError("point_radius must be finite and nonnegative")
    return float(value)


def matrix(value, columns, name):
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != 2 or result.shape[1] != columns or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite N x {columns} array")
    return np.ascontiguousarray(result)


def spheres_array(value):
    result = matrix(value, 4, "spheres")
    if np.any(result[:, 3] <= 0):
        raise ValueError("Sphere radii must be positive")
    return result


@dataclass(frozen=True)
class ObservedConfiguration:
    """Owned measured and planning states, with explicit boundary corrections.

    Arrays are read-only snapshots in ``joint_names`` order. ``configuration``
    is float32; ``measured`` and ``boundary_correction`` are float64. The latter
    excludes ordinary float32 rounding of joints already inside the limits.
    """
    joint_names: tuple[str, ...]
    measured: np.ndarray
    configuration: np.ndarray
    boundary_correction: np.ndarray
    clamped_joint_names: tuple[str, ...]
    reference_source: str = "measured"

    def __post_init__(self):
        for name, dtype in (("measured", np.float64), ("configuration", np.float32),
                            ("boundary_correction", np.float64)):
            value = np.array(getattr(self, name), dtype=dtype, copy=True, order="C")
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def adjusted(self) -> bool:
        return bool(self.clamped_joint_names)


@dataclass(frozen=True)
class PlanResult:
    """Complete validated paths and per-goal outcomes from a shared search budget."""
    joint_names: tuple[str, ...]
    trajectories: tuple[np.ndarray, ...]
    goal_indices: np.ndarray
    statuses: tuple[str, ...]
    iterations: np.ndarray
    locked_joints: tuple[str, ...]
    fixed_joints: dict[str, float]
    search_nanoseconds: int
    total_nanoseconds: int
    simd_batches: int
    simd_lane_checks: int
    max_active_lanes: int
    max_active_tasks: int

    @property
    def success(self) -> np.ndarray:
        return np.asarray(self.statuses) == 'success'


@dataclass(frozen=True)
class _TrajectoryValidationResult:
    """Discrete geometric checks in a single static environment.

    Segment i connects waypoint i to i+1 and includes both endpoints.
    Failure indices locate input waypoints/segments, not exact collision poses.
    """
    joint_names: tuple[str, ...]
    waypoint_valid: np.ndarray
    segment_valid: np.ndarray
    resolution: int

    @property
    def valid(self) -> bool:
        return bool(self.waypoint_valid.all() and self.segment_valid.all())

    @property
    def first_invalid_waypoint(self) -> int | None:
        indices = np.flatnonzero(~self.waypoint_valid)
        return int(indices[0]) if len(indices) else None

    @property
    def first_invalid_segment(self) -> int | None:
        indices = np.flatnonzero(~self.segment_valid)
        return int(indices[0]) if len(indices) else None




@dataclass(frozen=True)
class PointcloudUpdateResult:
    """Point IDs and work performed by one native CAPT batch update."""
    added_ids: np.ndarray
    removed_count: int
    affected_leaves: int
    recovered_leaves: int
    active_points: int
    native_nanoseconds: int
    total_nanoseconds: int

    def __post_init__(self):
        ids = np.array(self.added_ids, dtype=np.int64, copy=True)
        ids.setflags(write=False)
        object.__setattr__(self, 'added_ids', ids)


@dataclass(frozen=True)
class PlanningContext:
    """Reusable native environment bound to its creating MotionPlanning."""
    owner: object
    environment: object
    _voxel_state: object = None
    # Attachment checks write posed_spheres. Opaque or externally supplied
    # contexts must be treated as non-shareable.
    _read_only_queries: bool = False

    @property
    def voxel_grid(self):
        """Current owned CUDA voxel snapshot, read-only by contract, or None."""
        return None if self._voxel_state is None else self._voxel_state.grid


class MotionPlanning:
    def __init__(self, registry: RobotRegistry, spec: ModelSpec):
        self._gpu = None
        self.registry, self.spec = registry, spec
        self.backend = registry.backend
        self.native = getattr(self.backend, spec.module)
        self.joint_names = spec.joint_names
        import json
        from ..config import local_path
        from ..joint_coupling import JointCoupling
        metadata=json.loads(spec.manifest.read_text())
        self.coupling=JointCoupling(local_path(metadata['source_urdf'],spec.manifest.parent))
        self.self_filter_extra_margin_m = spec.self_filter_extra_margin_m
        self.limits = np.asarray(spec.limits, dtype=np.float64)
        if (tuple(self.native.joint_names()) != self.joint_names
                or self.native.end_effector() != spec.end_effector
                or self.native.dimension() != len(self.joint_names)
                or not np.allclose(self.native.lower_bounds(), self.limits[:, 0], atol=1e-6)
                or not np.allclose(self.native.upper_bounds(), self.limits[:, 1], atol=1e-6)):
            raise ValueError("Compiled model does not match publication metadata")
        if spec.planning_indices:
            locked = getattr(self.backend, spec.module + "_locked", None)
            expected = tuple(spec.joint_names[i] for i in spec.planning_indices)
            if locked is None or tuple(locked.joint_names()) != expected:
                raise ValueError("Compiled locked-gripper joint partition is stale; rebuild bindings")
        key = (self.backend.__name__, spec.module)
        with _IMPORT_LOCK:
            self._lock = _LOCKS.setdefault(key, threading.RLock())

    def configuration(self, joints) -> np.ndarray:
        """Exact named joint set or vector in published kernel order; radians/metres."""
        values = self._joint_values(joints)
        low, high = self._configuration_bounds()
        if np.any(values < low) or np.any(values > high):
            raise ValueError("Joint configuration is outside published limits")
        return np.ascontiguousarray(values, dtype=np.float32)

    def _joint_values(self, joints):
        if isinstance(joints, Mapping):
            if set(joints) == set(self.coupling.full_names):
                joints=self.coupling.expand(joints)
                joints={n:joints[n] for n in self.joint_names}
            if set(joints) != set(self.joint_names):
                raise ValueError(f"Supply exactly these joints: {self.joint_names}")
            joints = [joints[n] for n in self.joint_names]
        values = np.asarray(joints, dtype=np.float64)
        if values.shape != (len(self.joint_names),) or not np.isfinite(values).all():
            raise ValueError(f"Expected {len(self.joint_names)} finite joint values")
        return values

    def expand_trajectory(self, values, *, joint_order=None):
        """Expand reduced kernel waypoints to named physical URDF coordinates.

        Mimic coordinates are derived for every waypoint; no independent finger
        sampling or interpolation is introduced. Default order is URDF XML order.
        """
        values=self._configurations(values,'trajectory')
        names=self.coupling.full_names if joint_order is None else tuple(joint_order)
        if len(names)!=len(set(names)) or set(names)!=set(self.coupling.full_names):
            raise ValueError('joint_order must contain every physical joint exactly once')
        indices,a,b=self.coupling.tensor_parameters(names,list(self.joint_names))
        return values[:,indices]*np.asarray(a)+np.asarray(b)

    def configuration_from_observation(self, joints, *, reference_joints=None) -> ObservedConfiguration:
        """Keep finite measurements and derive an explicitly separate legal reference.

        Out-of-limit measurements are projected to the nearest representable
        in-limit values, or use the supplied complete legal reference. No
        physical tolerance gate, command or collision-free claim is implied.
        """
        measured = self._joint_values(joints)
        reference = None if reference_joints is None else self.configuration(reference_joints)
        low, high = self._configuration_bounds()
        low32, high32 = low.astype(np.float32), high.astype(np.float32)
        low32 = np.where(low32.astype(np.float64) < low,
                         np.nextafter(low32, np.float32(np.inf)), low32)
        high32 = np.where(high32.astype(np.float64) > high,
                          np.nextafter(high32, np.float32(-np.inf)), high32)
        if np.any(low32 > high32):
            raise ValueError("Joint limits contain no representable float32 configuration")
        outside = (measured < low) | (measured > high)
        if outside.any() and reference is not None:
            normalized = np.clip(reference.astype(np.float64), low32, high32)
            source = "provided_reference"
            changed = normalized != measured
        else:
            normalized = np.clip(measured, low32, high32)
            source = "projected" if outside.any() else "measured"
            changed = normalized != measured
        configuration = self.configuration(normalized)
        if source == "measured" and changed.any():
            source = "projected"
        return ObservedConfiguration(self.joint_names, measured, configuration,
                                     np.where(changed, configuration.astype(np.float64) - measured, 0.),
                                     tuple(n for n, c in zip(self.joint_names, changed) if c), source)

    def _configuration_bounds(self):
        """Bounds shared by scalar, batch and IK-result validation."""
        native_low = np.asarray(self.native.lower_bounds(), dtype=np.float64)
        native_high = np.asarray(self.native.upper_bounds(), dtype=np.float64)
        return (np.minimum(self.limits[:, 0], native_low),
                np.maximum(self.limits[:, 1], native_high))

    def _configurations(self, joints, name):
        # Validate the whole batch before float32 conversion, without a Python
        # loop and repeated native-bound lookups for every input state.
        values = np.asarray(joints, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.joint_names):
            raise ValueError(f"{name} must be a finite N x {len(self.joint_names)} array")
        finite = np.isfinite(values).all(axis=1)
        low, high = self._configuration_bounds()
        bounded = ((values >= low) & (values <= high)).all(axis=1)
        invalid = np.flatnonzero(~(finite & bounded))
        if len(invalid):
            index = int(invalid[0])
            reason = ('Joint configuration is outside published limits' if finite[index]
                      else f'Expected {len(self.joint_names)} finite joint values')
            raise ValueError(f'{name}[{index}]: {reason}')
        return np.ascontiguousarray(values, dtype=np.float32)

    def _cuda_kinematics(self):
        from .kinematics import CUDAKinematics
        if self._gpu is None:
            self._gpu = CUDAKinematics(self)
        return self._gpu

    @property
    def ik_joint_names(self) -> tuple[str, ...]:
        """CUDA IK serial-chain joint order; may exclude gripper joints."""
        with self._lock:
            return self._cuda_kinematics().joint_names

    def _sphere_batch(self, joints):
        """Validated GPU spheres in the same native order as fk()."""
        values = self._configurations(joints, "joints")
        with self._lock:
            gpu = self._cuda_kinematics()
            with gpu.torch.no_grad():
                if gpu.sphere_order is None:
                    gpu.prepare_sphere_order()
                return gpu.sphere_tensor(values)[:, gpu.sphere_order]

    def fk(self, joints) -> np.ndarray:
        """CUDA batched FK: (B,D) -> (B,N,4), preserving VAMP sphere order."""
        values = self._configurations(joints, "joints")
        with self._lock:
            return self._cuda_kinematics().fk(values, spheres=True)

    def eefk(self, joints) -> np.ndarray:
        """CUDA batched FK: (B,D) -> (B,4,4) T_root_eef matrices."""
        values = self._configurations(joints, "joints")
        with self._lock:
            return self._cuda_kinematics().fk(values, spheres=False)

    def ik(self, target_poses, *, gripper=None, reference_joints=None,
                 retry_configs=None, num_retries=32, num_solutions=None, joint_limits=None, solver_options=None,
                 pointcloud=None, point_radius=None, spheres=None, attachment=None,
                 query_radius_range=None, config_path=None, context=None) -> CollisionIKResult:
        """CUDA IK plus SIMD collision screening of complete joint configurations.

        Omitting scene geometry still checks self-collision. Gripper defaults to
        the published maximum opening. Before supplying a pointcloud, call
        filter_self_from_pointcloud with the observation-time joint state and
        attachment. No filtering runs here. num_solutions caps the total output
        across all targets; eligible attempts are sampled without target priority.
        Attachment is ordinary sphere/transform data, not a native object.
        """
        from .ik_collision import solve_with_collision
        environment = self._make_environment(
            pointcloud=pointcloud, point_radius=point_radius, spheres=spheres,
            attachment=attachment, query_radius_range=query_radius_range, config_path=config_path, context=context)
        return solve_with_collision(
            self, target_poses, environment, gripper=gripper, reference_joints=reference_joints,
            retry_configs=retry_configs, num_retries=num_retries, joint_limits=joint_limits,
            solver_options=solver_options, num_solutions=num_solutions)

    def ik_kinematics(self, target_poses, *, retry_configs=None, num_retries=32,
                      joint_limits=None, solver_options=None):
        """Pure batched CUDA IK; returns arm-only IKResult without collision checks.

        Intended for caller-controlled contact motions. Convergence is a
        kinematic result and does not establish state or trajectory safety.
        Seeds use ik_joint_names order, with shape (R,A) or (B,R,A).
        """
        with self._lock:
            return self._cuda_kinematics().ik(
                target_poses, retry_configs=retry_configs, num_retries=num_retries,
                joint_limits=joint_limits, solver_options=solver_options)

    def ik_track(self, target_poses, start, *, num_solutions=None, num_retries=32,
                       retry_configs=None, max_joint_step=0.25, joint_limits=None, solver_options=None,
                       filtered_pointcloud=None, point_radius=None, spheres=None, attachment=None,
                       query_radius_range=None, config_path=None, context=None, group_contexts=None) -> IKTrackResult:
        """Track (B,K,4,4) targets with CUDA IK and attachment-aware VAMP checks.

        Each start may be shared or per group. Non-IK joints stay at start values.
        Returned valid_trajectories include starts and every target. Point clouds
        must already be filtered using the observation state and attachment.
        group_contexts optionally binds each target group to its own prepared
        world. Each CUDA step is shared; collision predicates use the bound world.
        """
        from .ik_track import track_batch
        if group_contexts is not None:
            if any(x is not None for x in (context, filtered_pointcloud, point_radius, spheres, attachment,
                                           query_radius_range, config_path)):
                raise ValueError("Pass group_contexts OR shared geometry")
            if len(group_contexts) != len(target_poses):
                raise ValueError("Supply one planning context per target group")
            if any(not isinstance(c, PlanningContext) or c.owner is not self for c in group_contexts):
                raise ValueError("All planning contexts must belong to the tracking robot")
            environments = tuple(c.environment for c in group_contexts)
            read_only = all(c._read_only_queries for c in group_contexts)
            environment = None
        else:
            environments = None
            read_only = context._read_only_queries if isinstance(context, PlanningContext) else attachment is None
            environment = self._collision_context(self._make_environment(
                pointcloud=filtered_pointcloud, point_radius=point_radius, spheres=spheres,
                attachment=attachment, query_radius_range=query_radius_range, config_path=config_path, context=context))
        with self._lock:
            return track_batch(self, target_poses, start, environment, environments=environments, read_only=read_only,
                               num_solutions=num_solutions,
                               num_retries=num_retries, retry_configs=retry_configs,
                               max_joint_step=max_joint_step, joint_limits=joint_limits,
                               solver_options=solver_options)

    def _attachment(self, attachment):
        """Native rigid attachment; sphere coordinates are in the object frame."""
        if not isinstance(attachment, Mapping) or set(attachment) != {"spheres", "T_eef_object"}:
            raise ValueError("attachment must contain exactly spheres and T_eef_object")
        balls = spheres_array(attachment["spheres"])
        if not len(balls):
            raise ValueError("Attachment must contain at least one sphere")
        transform = np.asarray(attachment["T_eef_object"], dtype=np.float32)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)):
            raise ValueError("T_eef_object must be a rigid 4 x 4 transform")
        result = self.backend.Attachment(np.ascontiguousarray(transform))
        if hasattr(result, "_add_sphere_array"):
            result._add_sphere_array(balls)
        else:
            result.add_spheres([self.backend.Sphere(s[:3].tolist(), float(s[3])) for s in balls])
        return result

    def _make_environment(self, *, pointcloud=None, point_radius=None, spheres=None,
                          attachment=None, query_radius_range=None, config_path=None, context=None,
                          updatable_pointcloud=False):
        """Native environment; every obstacle is expressed in the model root frame.

        With an attachment and a point cloud, specify query_radius_range covering
        both robot and payload sphere radii (VAMP CAPT build requirement).
        """
        if context is not None:
            if updatable_pointcloud:
                raise ValueError('Pass context OR updatable_pointcloud geometry, not both')
            if not isinstance(context, PlanningContext) or context.owner is not self:
                raise ValueError('Planning context belongs to another model')
            if any(x is not None for x in (pointcloud, point_radius, spheres, attachment, query_radius_range)):
                raise ValueError('Pass context OR geometry, not both')
            return context.environment
        if not isinstance(updatable_pointcloud, (bool, np.bool_)):
            raise TypeError('updatable_pointcloud must be boolean')
        if updatable_pointcloud and pointcloud is None:
            raise ValueError('An updatable context requires pointcloud, possibly empty (0,3)')
        point_radius = _point_radius(point_radius, config_path)
        if attachment is not None:
            attachment = self._attachment(attachment)
        env = self.backend.Environment()
        if pointcloud is not None:
            points = matrix(pointcloud, 3, "pointcloud")
            if attachment is not None and query_radius_range is None:
                raise ValueError("Set query_radius_range to cover robot AND attachment radii")
            rmin, rmax = query_radius_range or self.native.min_max_radii()
            native_min, native_max = self.native.min_max_radii()
            if (not np.isfinite([rmin, rmax]).all() or not 0 < rmin <= rmax
                    or rmin > native_min or rmax < native_max):
                raise ValueError("query_radius_range must cover all robot sphere radii")
            if hasattr(env, "_add_array") and (updatable_pointcloud or len(points)):
                env._add_array(points, float(rmin), float(rmax), float(point_radius), bool(updatable_pointcloud))
            elif updatable_pointcloud:
                env.add_pointcloud(points.tolist(), float(rmin), float(rmax), float(point_radius), True)
            elif len(points):
                env.add_pointcloud(points.tolist(), float(rmin), float(rmax), float(point_radius))
        if spheres is not None:
            for ball in spheres_array(spheres):
                env.add_sphere(self.backend.Sphere(ball[:3].tolist(), float(ball[3])))
        if attachment is not None:
            env.attach(attachment)
        return env

    def _environment(self, environment):
        if environment is None:
            return self.backend.Environment()
        if isinstance(environment, getattr(self.native, 'CollisionContext', ())):
            return environment
        if not isinstance(environment, self.backend.Environment):
            raise TypeError("Environment must come from this registry's backend")
        return environment

    def _collision_context(self, environment):
        context = getattr(self.native, 'CollisionContext', None)
        if context is None:
            raise NotImplementedError('Rebuild VAMP bindings for reusable SIMD collision contexts')
        return environment if isinstance(environment, context) else context(environment)

    def filter_self_from_pointcloud(self, points, observed_joints, *, point_radius=None,
                                    attachment=None, config_path=None, return_indices=False) -> np.ndarray:
        """Native robot/payload filter with the configured global expansion.

        Pose the payload using native EEF FK and Attachment.set_ee_pose, then
        pass its posed spheres as environment geometry to the native filter.
        Both robot and payload use point_radius + self_filter_extra_margin_m.
        """
        point_radius = _point_radius(point_radius, config_path)
        points = matrix(points, 3, "points")
        joints = self._joint_values(observed_joints)
        if np.any(np.abs(joints) > np.finfo(np.float32).max):
            raise ValueError("Observed joints cannot be represented by the native float32 model")
        joints = np.ascontiguousarray(joints, dtype=np.float32)
        environment = self.backend.Environment()
        if attachment is not None:
            payload = self._attachment(attachment)
            payload.set_ee_pose(self.native.eefk(joints))
            if hasattr(environment, "_add_posed"):
                environment._add_posed(payload)
            else:
                for sphere in payload.posed_spheres:
                    environment.add_sphere(sphere)
        if hasattr(self.native, "_filter_rows"):
            keep = np.asarray(self.native._filter_rows(
                points, float(point_radius + self.self_filter_extra_margin_m), joints, environment), dtype=np.int64)
            return keep if return_indices else points[keep]
        filtered = self.native.filter_self_from_pointcloud(
            points.tolist(), float(point_radius + self.self_filter_extra_margin_m), joints, environment)
        result = np.asarray(filtered, dtype=np.float32).reshape(-1, 3)
        if not return_indices: return result
        # Recover voxel rows in one NumPy batch. Native geometry predicates
        # retain/drop equal coordinates together, including duplicate rows.
        # Verify the exact subsequence before accepting byte-wise membership;
        # the fallback also preserves signed-zero/partial-duplicate semantics.
        if len(points) == len(result) and np.array_equal(points, result):
            return np.arange(len(points), dtype=np.int64)
        records = np.dtype((np.void, 3 * points.dtype.itemsize))
        ids = np.flatnonzero(np.isin(points.view(records).ravel(), result.view(records).ravel()))
        if np.array_equal(points[ids], result): return ids
        ids=[];cursor=0
        for i, row in enumerate(points):
            if cursor < len(result) and np.array_equal(row, result[cursor]):
                ids.append(i);cursor+=1
        if cursor != len(result): raise RuntimeError('Native filter violated subsequence contract')
        return np.asarray(ids, dtype=np.int64)

    def validate(self, joints, *, pointcloud=None, point_radius=None, spheres=None,
                 attachment=None, query_radius_range=None, config_path=None, context=None) -> bool | np.ndarray:
        """Native CPU SIMD state check; (D,) -> bool, (B,D) -> bool[B]."""
        with self._lock:
            return self._validate(joints, self._make_environment(
                pointcloud=pointcloud, point_radius=point_radius, spheres=spheres,
                attachment=attachment, query_radius_range=query_radius_range, config_path=config_path, context=context))

    def _validate(self, joints, environment):
        env = self._environment(environment)
        if isinstance(env, getattr(self.native, 'CollisionContext', ())):
            batch = not isinstance(joints, Mapping) and np.asarray(joints).ndim == 2
            values = self._configurations(joints, 'joints') if batch else self.configuration(joints)[None]
            result = np.asarray(env.validate(values), dtype=bool)
            return result if batch else bool(result[0])
        if not isinstance(joints, Mapping) and np.asarray(joints).ndim == 2:
            values = self._configurations(joints, "joints")
            if not getattr(self.native, "batch_validate_width", 0):
                raise NotImplementedError("Rebuild VAMP bindings for SIMD batch validation")
            return np.asarray(self.native.validate(values, env, False), dtype=bool)
        return bool(self.native.validate(self.configuration(joints), env, False))

    def _validate_trajectory(self, waypoints, environment=None):
        env = self._environment(environment)
        is_scalar = isinstance(env, self.backend.Environment)
        has_polytopes = getattr(self.backend, '_has_polytopes', None)
        if not is_scalar or (has_polytopes is not None and not has_polytopes(env)):
            return self._validate_trajectories([waypoints], self._collision_context(env))[0]
        values = self._configurations(waypoints, "waypoints")
        if not len(values):
            raise ValueError("Cannot validate an empty trajectory")
        # Upstream GJK is scalar; contexts explicitly reject polytopes.
        waypoint_valid = np.asarray([self.native.validate(q, env, False) for q in values], dtype=bool)
        segment_valid = np.zeros(len(values) - 1, dtype=bool)
        for i in range(len(segment_valid)):
            if waypoint_valid[i] and waypoint_valid[i + 1]:
                path = self.native.Path()
                path.append(values[i])
                path.append(values[i + 1])
                segment_valid[i] = path.validate(env)
        waypoint_valid.setflags(write=False)
        segment_valid.setflags(write=False)
        return _TrajectoryValidationResult(self.joint_names, waypoint_valid, segment_valid,
                                          int(self.native.resolution()))

    def _validate_trajectories(self, trajectories, environment):
        """One state batch and one cross-trajectory motion batch in one snapshot."""
        values = [self._configurations(path, 'waypoints') for path in trajectories]
        if any(not len(path) for path in values):
            raise ValueError('Cannot validate an empty trajectory')
        if not values:
            return []
        context = self._collision_context(environment)
        offsets = np.cumsum([0] + [len(path) for path in values])
        states = np.asarray(context.validate(np.concatenate(values)), dtype=bool)
        starts, goals, locations = [], [], []
        results = []
        for index, path in enumerate(values):
            valid = states[offsets[index]:offsets[index+1]].copy()
            segments = np.zeros(len(path)-1, dtype=bool)
            eligible = np.flatnonzero(valid[:-1] & valid[1:])
            if len(eligible):
                starts.append(path[eligible]); goals.append(path[eligible+1])
                locations.append((segments, eligible))
            results.append(_TrajectoryValidationResult(self.joint_names, valid, segments, int(self.native.resolution())))
        if starts:
            checked = np.asarray(context.validate_motions(np.concatenate(starts),np.concatenate(goals)).valid,dtype=bool)
            offset = 0
            for segments, eligible in locations:
                segments[eligible] = checked[offset:offset+len(eligible)]
                offset += len(eligible)
        for result in results:
            result.waypoint_valid.setflags(write=False)
            result.segment_valid.setflags(write=False)
        return results

    def _rrtc_settings(self, settings):
        options = self.backend.RRTCSettings() if settings is None else settings
        if not isinstance(options, self.backend.RRTCSettings):
            raise TypeError("settings must be this registry's RRTCSettings")
        if (not np.isfinite([options.range, options.radius, options.alpha, options.min_radius, options.tree_ratio]).all()
                or options.range <= 0 or options.radius <= 0 or options.min_radius <= 0
                or options.tree_ratio <= 0 or options.alpha < 0 or options.max_samples < 2):
            raise ValueError("Invalid RRTC settings")
        return options

    def _locked_joint_indices(self, lock_joints):
        if lock_joints is None:
            return ()
        if isinstance(lock_joints, (str, bytes, Mapping)):
            raise ValueError('lock_joints must be a sequence of joint names')
        try:
            names = tuple(lock_joints)
        except TypeError as error:
            raise ValueError('lock_joints must be a sequence of joint names') from error
        if any(not isinstance(name, str) for name in names) or len(set(names)) != len(names):
            raise ValueError('lock_joints must contain unique joint names')
        if set(names) - set(self.coupling.full_names):
            raise ValueError('lock_joints contains unknown joints')
        names=tuple({self.coupling.mapping[n][0] for n in names})
        return tuple(i for i, name in enumerate(self.joint_names) if name in names)

    def _trajectory_resolution(self, config_path):
        source = (Path(config_path) if config_path is not None
                  else files("roboeden_robot").joinpath("package_config.toml"))
        config = tomllib.loads(source.read_text(encoding="utf-8"))
        if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
            raise ValueError("Unsupported packages config schema_version; expected 1")
        try:
            resolution = config["motion_planning"]["interpolation"]["resolution"]
        except (KeyError, TypeError) as error:
            raise ValueError("Missing motion_planning.interpolation.resolution in packages config") from error
        if type(resolution) is not int or resolution < 1:
            raise ValueError("motion_planning.interpolation.resolution must be a positive integer")
        return resolution

    def _postprocess_trajectories(self, planned, environment, resolution, fixed, *, read_only=False):
        native = self.native
        output = [None] * len(planned)
        pending = list(range(len(planned)))
        for simplify in (True, False):
            candidates, indices = [], []
            for index in pending:
                source = planned[index]
                path = native.Path()
                for value in source:
                    path.append(np.ascontiguousarray(value))
                if simplify:
                    path = environment.simplify(path, self.backend.SimplifySettings(), native.halton()).path
                path.interpolate_to_resolution(resolution)
                waypoints = np.asarray(path.numpy()).copy()
                waypoints[:, list(fixed)] = source[0, list(fixed)]
                if (len(waypoints) < 2 or not np.array_equal(waypoints[0], source[0])
                        or not np.array_equal(waypoints[-1], source[-1])):
                    continue
                try:
                    self._configurations(waypoints, 'postprocessed_waypoints')
                except ValueError:
                    continue
                indices.append(index); candidates.append(waypoints)
            if read_only and len(candidates) >= 8 and sum(map(len, candidates)) >= 256:
                # The caller owns the model lock until every native query finishes.
                # Only share a context with no mutable attachment pose buffer.
                from concurrent.futures import ThreadPoolExecutor
                workers = min(8, len(candidates) // 2)
                splits = np.linspace(0, len(candidates), workers + 1, dtype=int)
                chunks = [candidates[a:b] for a, b in zip(splits, splits[1:])]
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    batches = pool.map(lambda batch: self._validate_trajectories(batch, environment), chunks)
                    checks = [check for batch in batches for check in batch]
            else:
                checks = self._validate_trajectories(candidates, environment)
            for index, path, checked in zip(indices, candidates, checks):
                if checked.valid:
                    output[index] = path
            pending = [i for i in pending if output[i] is None]
            if not pending:
                break
        return output

    def plan_trajectory(self, start, goals, *, time_limit, filtered_pointcloud=None,
                              point_radius=None, attachment=None, query_radius_range=None,
                              lock_joints=None, settings=None, config_path=None, context=None) -> PlanResult:
        """Cross-task SIMD RRTC under one search deadline, then validated postprocessing.

        time_limit bounds native search cooperatively, not point-cloud construction
        or simplification/interpolation/final validation. All goals are equally
        acceptable. Returns at most one successful trajectory per goal index.
        """
        began = time.perf_counter_ns()
        if (isinstance(time_limit, (bool, np.bool_)) or not np.isscalar(time_limit)
                or not np.isfinite(time_limit) or time_limit <= 0):
            raise ValueError('time_limit must be finite and positive')
        a = self.configuration(start)
        goals = self._configurations(goals, 'goals')
        options = self._rrtc_settings(settings)
        fixed = self._locked_joint_indices(lock_joints)
        if not np.all(goals[:, list(fixed)] == a[list(fixed)]):
            raise ValueError("Locked joints in all goals must equal start's values")
        native = self.native
        if not hasattr(native, 'rrtc_batch'):
            raise NotImplementedError('Rebuild VAMP bindings for SIMD batch planning')
        resolution = self._trajectory_resolution(config_path)
        if filtered_pointcloud is None and context is None:
            raise ValueError('filtered_pointcloud must be an explicit point array')
        environment = self._make_environment(pointcloud=filtered_pointcloud, point_radius=point_radius,
                                             attachment=attachment, query_radius_range=query_radius_range,
                                             config_path=config_path, context=context)
        fixed_joints = {self.joint_names[i]: float(a[i]) for i in fixed}
        with self._lock:
            environment = self._collision_context(environment)
            result = environment.rrtc_batch(a, goals.tolist(), options,
                                       float(time_limit), native.halton(), list(fixed))
            trajectories, accepted = [], []
            statuses = list(result.statuses)
            planned = []
            for index, path in zip(result.goal_indices, result.paths):
                values = np.asarray(path.numpy())
                waypoints = values.copy()
                if (len(waypoints) < 2 or not np.array_equal(waypoints[0], a)
                        or not np.array_equal(waypoints[-1], goals[index])):
                    raise RuntimeError('Native batch planner returned incorrect endpoints')
                if not np.all(waypoints[:, list(fixed)] == a[list(fixed)]):
                    raise RuntimeError('Native batch planner changed locked joints')
                planned.append(waypoints)
            read_only = context._read_only_queries if context is not None else attachment is None
            processed_paths = self._postprocess_trajectories(planned, environment, resolution, fixed,
                                                             read_only=read_only)
            for index, processed in zip(result.goal_indices, processed_paths):
                if processed is None:
                    statuses[index] = 'postprocessing_failed'
                    continue
                accepted.append(index)
                trajectories.append(processed)
        return PlanResult(self.joint_names, tuple(trajectories), np.asarray(accepted, dtype=np.int64),
                               tuple(statuses), np.asarray(result.iterations, dtype=np.int64),
                               tuple(fixed_joints), fixed_joints, int(result.nanoseconds), time.perf_counter_ns() - began,
                               int(result.simd_batches), int(result.simd_lane_checks), int(result.max_active_lanes),
                               int(getattr(result, 'max_active_tasks', result.max_active_lanes)))


    def prepare_context(self, *, updatable_pointcloud=False, **geometry):
        """Build reusable geometry; optionally enable explicit batched point edits."""
        with self._lock:
            return PlanningContext(self, self._collision_context(self._make_environment(
                **geometry, updatable_pointcloud=updatable_pointcloud)),
                _read_only_queries=geometry.get("attachment") is None)

    def update_pointcloud(self, context, *, remove_ids=(), add_points=None):
        """Edit one updatable context in place, once per affected CAPT leaf.

        IDs start at zero in the initial cloud's row order. Added IDs are
        monotonic, never reused, and returned in add_points order. Invalid,
        deleted or duplicate removal IDs reject the batch before mutation.
        Coordinates are finite float32 (N,3), in model-root meters. Duplicate
        coordinates remain separate points. None adds nothing.
        """
        if isinstance(context, PlanningContext) and context._voxel_state is not None:
            raise ValueError('Use update_voxel_context for a voxel-backed context')
        return self._update_pointcloud(context, remove_ids=remove_ids, add_points=add_points)

    def _update_pointcloud(self, context, *, remove_ids=(), add_points=None):
        began = time.perf_counter_ns()
        if not isinstance(context, PlanningContext) or context.owner is not self:
            raise ValueError('Planning context belongs to another model')
        ids = np.asarray(remove_ids)
        if (ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu')
                or np.any(ids < 0) or np.any(ids >= np.iinfo(np.uint32).max)):
            raise ValueError('remove_ids must be a 1-D array of nonnegative point IDs')
        points = np.empty((0, 3), dtype=np.float32) if add_points is None else matrix(add_points, 3, 'add_points')
        with self._lock:
            result = context.environment.update_pointcloud(ids.tolist(), points.tolist())
            return PointcloudUpdateResult(result.added_ids, result.removed_count, result.affected_leaves,
                result.recovered_leaves, result.active_points, result.nanoseconds, time.perf_counter_ns() - began)

    def prepare_voxel_context(self, voxels, *, T_root_world=None, point_radius=None, spheres=None,
                              attachment=None, query_radius_range=None, config_path=None):
        """Build one updatable CAPT from already filtered voxel centers."""
        from .voxel_context import prepare
        return prepare(self, voxels, T_root_world, dict(point_radius=point_radius, spheres=spheres,
            attachment=attachment, query_radius_range=query_radius_range, config_path=config_path))

    def update_voxel_context(self, context, voxels):
        """GPU voxel difference and ID mapping; transfer only changed geometry."""
        from .voxel_context import update
        return update(self, context, voxels)

    def fork_context(self, context, *, attachment=None):
        """Copy a context without rebuilding CAPT; replace or clear attachment.

        The returned native buffers and voxel ID map are independent. Payload
        sphere radii must fit the source CAPT query range. None clears payload.
        """
        from .voxel_context import fork
        return fork(self, context, attachment)

    def validate_motions(self, starts, goals, *, context, check_starts=True):
        """Batch native sampled segment checks, including goals, in one context.

        With check_starts=False, callers must cover every start separately or as
        another segment's goal in the same complete-path acceptance decision.
        Preserves the context's attachment policy; validates finite inputs and
        published joint limits before calling native collision checks.
        """
        if not isinstance(check_starts, (bool, np.bool_)):
            raise TypeError('check_starts must be boolean')
        a = self._configurations(starts, 'starts')
        b = self._configurations(goals, 'goals')
        if a.shape != b.shape:
            raise ValueError('starts and goals must have equal (B,D) shapes')
        with self._lock:
            environment = self._collision_context(self._make_environment(context=context))
            valid = self._validate(a, environment) if check_starts else np.ones(len(a), dtype=bool)
            eligible = np.flatnonzero(valid)
            if len(eligible):
                valid[eligible] = np.asarray(environment.validate_motions(a[eligible], b[eligible]).valid, dtype=bool)
            return valid

    def validate_observed_motion(self, measured, goal, *, context):
        """Check a finite measured start (possibly outside limits) to a legal goal.

        Includes both endpoints and the native sampled segment, with the given
        context's self/environment/attachment policy. This is collision evidence,
        not permission to command the measured state or a controller speed check.
        Ordinary configuration and planning APIs keep their strict limit checks.
        """
        if context is None:
            raise ValueError('An explicit planning context is required')
        values = self._joint_values(measured)
        if np.any(np.abs(values) > np.finfo(np.float32).max):
            raise ValueError('Measured joints exceed float32 representation')
        start = np.ascontiguousarray(values[None], dtype=np.float32)
        target = self.configuration(goal)[None]
        with self._lock:
            environment = self._collision_context(self._make_environment(context=context))
            if not np.all(environment.validate(np.concatenate((start, target)))):
                return False
            return bool(environment.validate_motions(start, target).valid[0])
