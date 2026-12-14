"""Action-local planning for the distributed FR3 empty-hand drawer skills."""
from functools import cached_property, lru_cache
import importlib.util
import sysconfig
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .api import PlanningContext, _point_radius
from .config import get_workspace_radius
from ..vamp_environment import _body_points, _Clock


@lru_cache(maxsize=4)
def _load_extension(path):
    spec = importlib.util.spec_from_file_location('_fr3_drawer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extension_for(model):
    """Load only the companion built for this FR3 binding and Python ABI."""
    if (getattr(model.backend, '__name__', '') != '_roboeden_vamp_be24a08375375415'
            or model.spec.module != 'f_r3_real_robot'):
        return None
    filename = '_fr3_drawer' + sysconfig.get_config_var('EXT_SUFFIX')
    path = model.spec.manifest.parent / 'drawer_native' / filename
    return _load_extension(path) if path.is_file() else None


def for_robot(robot):
    """Other robot publications use their ordinary motion planner."""
    if getattr(robot, 'robot_id', None) != 'fr3_real' or robot.attachment is not None:
        return None
    extension = extension_for(robot.motion_planning)
    return DrawerPlanner(robot.motion_planning, extension) if extension is not None else None


class DrawerCloud:
    """An immutable exact point index, with a CAPT for native search and fallback IK."""

    def __init__(self, planner, points, radius):
        self.planner = planner
        self.pointcloud = np.ascontiguousarray(points, dtype=np.float32)
        self.point_radius = radius
        self.index = planner.extension.Index(self.pointcloud)

    @property
    def context(self):
        return self

    @cached_property
    def native_context(self):
        mp = self.planner.model
        env = mp.backend.Environment()
        low, _ = mp.native.min_max_radii()
        # FR3 link-level coarse checks also query the 17.883 cm bounding sphere.
        high = 0.17883169651031494
        if len(self.pointcloud) > 1:
            self.planner.extension.append(env, self.pointcloud, low, high, self.point_radius, 64)
        elif len(self.pointcloud):
            env.add_pointcloud(self.pointcloud.tolist(), low, high, self.point_radius)
        return PlanningContext(mp, mp._collision_context(env))

    def states_valid(self, states):
        states = np.ascontiguousarray(states, dtype=np.float32)
        valid = np.asarray(self.planner.empty.validate(states), dtype=bool)
        if valid.any():
            kin = self.planner.model._cuda_kinematics()
            with kin.torch.no_grad():
                balls = kin.sphere_tensor(states[valid]).cpu().contiguous().numpy()
            valid[valid] = self.index.valid(balls, self.point_radius)
        return valid

    def path_valid(self, path):
        if not self.states_valid(path).all():
            return False
        samples, _ = self.planner.extension.samples(path[:-1], path[1:])
        return len(samples) == 0 or self.states_valid(samples).all()


class DrawerPlanner:
    """Single-action planner. Only the drawer skills' fixed-gripper calls use it."""

    def __init__(self, model, extension):
        self.model = model
        self.extension = extension
        self.low, self.high = model._configuration_bounds()
        self.empty = model.prepare_context().environment
        self.use_local_contact = True
        self.used_local_contact = False

    def __getattr__(self, name):
        return getattr(self.model, name)

    def environment(self, observation, config_path):
        from roboeden_pointcloud import get_voxel_radius

        radius = _point_radius(None, config_path)
        _, _, raw, _, keep = _body_points(self.model, observation, radius,
                                          get_voxel_radius(config_path),
                                          get_workspace_radius(config_path), _Clock())
        cloud = self.prepare_context(pointcloud=raw[keep], point_radius=radius)
        # Prepare the native search context before planning; it is never edited.
        _ = cloud.native_context
        return cloud

    def prepare_context(self, *, pointcloud, point_radius):
        return DrawerCloud(self, pointcloud, point_radius)

    def _solve(self, target, start):
        state = np.array(start, np.float32, order='C', copy=True)
        if not self.extension.solve(np.ascontiguousarray(target, np.float64), state, self.low, self.high):
            return None
        pose = self.model.native.eefk(state)
        angle = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).magnitude()
        if np.linalg.norm(target[:3, 3] - pose[:3, 3]) < .0002 and angle < .002:
            return self.model.configuration(state)
        return None

    def ik(self, targets, *, gripper, reference_joints, context, **options):
        if self.use_local_contact:
            seed = reference_joints.copy()
            for name, value in gripper.items():
                seed[self.model.joint_names.index(name)] = value
            for i, target in enumerate(targets):
                state = self._solve(target, seed)
                if state is not None and context.states_valid(state[None])[0]:
                    self.used_local_contact = True
                    return SimpleNamespace(valid_indices=np.array([[i, 0]]), valid_solutions=state[None])
        return self.model.ik(targets, gripper=gripper, reference_joints=reference_joints,
                             context=context.native_context, **options)

    def ik_track(self, targets, start, *, context, num_retries):
        path = [start]
        for target in targets[0]:
            state = self._solve(target, path[-1])
            if state is None or np.max(np.abs(state[:7] - path[-1][:7])) > .25:
                break
            path.append(state)
        else:
            states = self.model._configurations(path, 'drawer track')
            if context.path_valid(states):
                return SimpleNamespace(valid_indices=np.array([[0, 0]]), valid_trajectories=states[None])
        return self.model.ik_track(targets, start, num_retries=num_retries, context=context.native_context)

    def validate_observed_motion(self, measured, goal, *, context):
        # The measured start can lie just outside a planning bound.
        path = np.ascontiguousarray([self.model._joint_values(measured), self.model.configuration(goal)],
                                    dtype=np.float32)
        return np.isfinite(path).all() and context.path_valid(path)

    def plan_trajectory(self, start, goals, *, context, lock_joints, **options):
        a = self.model.configuration(start)
        b = self.model.configuration(goals[0])
        fixed = list(self.model._locked_joint_indices(lock_joints))
        if np.array_equal(a[fixed], b[fixed]):
            path = self.model.native.Path()
            path.append(a)
            path.append(b)
            path.interpolate_to_resolution(self.model._trajectory_resolution(options.get('config_path')))
            rows = np.asarray(path.numpy()).copy()
            rows[:, fixed] = a[fixed]
            rows = self.model._configurations(rows, 'direct drawer path')
            if np.array_equal(rows[0], a) and np.array_equal(rows[-1], b) and context.path_valid(rows):
                return SimpleNamespace(trajectories=[rows])
        return self.model.plan_trajectory(start, goals, context=context.native_context,
                                          lock_joints=lock_joints, **options)
