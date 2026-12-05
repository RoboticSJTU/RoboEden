"""Compose native CUDA IK with a batch collision-checking boundary.

No collision implementation lives here. Eligible full configurations are checked
with the robot's native SIMD validate overload in one call.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json

import numpy as np

from .kinematics import IKResult
from ..config import local_path


def candidate_budget(num_retries, num_solutions, targets):
    if type(num_retries) is not int or num_retries < 1:
        raise ValueError('num_retries must be a positive integer')
    if num_solutions is not None and (type(num_solutions) is not int or num_solutions < 1):
        raise ValueError('num_solutions must be a positive integer or None')
    groups = max(targets, 1)
    # Oversample the requested total by four, spread evenly across input groups.
    return num_retries if num_solutions is None else max(num_retries, (4 * num_solutions + groups - 1) // groups)


def select_solutions(mask, num_solutions, torch):
    """Sample the accepted pool globally without replacement or target priority."""
    indices = np.flatnonzero(mask)
    if num_solutions is None or len(indices) <= num_solutions:
        return mask.copy()
    chosen = torch.randperm(len(indices), device='cuda:0')[:num_solutions].cpu().numpy()
    selected = np.zeros_like(mask)
    selected.flat[indices[chosen]] = True
    return selected


@dataclass(frozen=True)
class CollisionIKResult:
    """All IK attempts and full-state collision masks, indexed by target/retry."""
    ik: IKResult
    joint_names: tuple[str, ...]
    solutions: np.ndarray
    gripper: dict[str, float]
    within_limits: np.ndarray
    collision_checked: np.ndarray
    collision_free: np.ndarray
    num_solutions: int | None = None
    selected: np.ndarray | None = None

    @property
    def valid(self) -> np.ndarray:
        mask = self.ik.converged & self.within_limits & self.collision_checked & self.collision_free
        return mask if self.selected is None else mask & self.selected

    @property
    def valid_solutions(self) -> np.ndarray:
        """Accepted full configurations in target-major, retry-minor order."""
        return self.solutions[self.valid]

    @property
    def valid_indices(self) -> np.ndarray:
        """(K,2) source target/retry indices for valid_solutions."""
        return np.argwhere(self.valid)


def gripper_state(model, gripper):
    """Resolve named gripper state from the published robot configuration."""
    spec = model.registry.models.get(f"{model.spec.robot_id}/gripper")
    names = () if spec is None else spec.joint_names
    if gripper is None:
        if not names:
            return {}
        directory = model.spec.manifest.parent
        profile = json.loads((directory / 'robot_config.json').read_text())
        if 'graspgenx_config' not in profile:
            raise ValueError('No published maximum-open gripper state; supply gripper explicitly')
        descriptor = json.loads(local_path(profile['graspgenx_config'], directory).read_text())
        gripper = descriptor['open']
    if isinstance(gripper,Mapping) and spec is not None:
        from ..joint_coupling import JointCoupling
        metadata=json.loads(spec.manifest.read_text())
        coupling=JointCoupling(local_path(metadata['source_urdf'],spec.manifest.parent))
        expanded=coupling.expand(gripper)
        gripper={n:expanded[n] for n in names}
    if not isinstance(gripper, Mapping) or set(gripper) != set(names):
        raise ValueError(f'gripper must specify exactly the published joints: {names}')
    values = np.asarray([gripper[n] for n in names], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('gripper values must be finite')
    indices = [model.joint_names.index(n) for n in names]
    bounds = model.limits[indices]
    if (np.any(values < np.minimum(bounds[:, 0], bounds[:, 0].astype(np.float32)))
            or np.any(values > np.maximum(bounds[:, 1], bounds[:, 1].astype(np.float32)))):
        raise ValueError('gripper values are outside published limits')
    return dict(zip(names, values.tolist()))


def solve_with_collision(model, target_poses, environment, *, gripper, reference_joints,
                         retry_configs, num_retries, joint_limits, solver_options, num_solutions=None):
    env = model._environment(environment)
    poses = np.asarray(target_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError('target_poses must have shape (B,4,4)')
    budget = candidate_budget(num_retries, num_solutions, len(poses))
    grip = gripper_state(model, gripper)
    ik_names = model.ik_joint_names
    if set(grip) & set(ik_names):
        raise ValueError('Published IK chain includes gripper joints; fixed gripper composition is unsupported')
    if reference_joints is None:
        missing = set(model.joint_names) - set(ik_names) - set(grip)
        if missing:
            raise ValueError(f'reference_joints is required for non-IK/non-gripper joints: {sorted(missing)}')
        # Every column will be supplied by either the IK result or gripper state.
        reference = np.zeros((len(poses), len(model.joint_names)), dtype=np.float32)
    elif isinstance(reference_joints, Mapping) or np.asarray(reference_joints).ndim == 1:
        reference = np.broadcast_to(model.configuration(reference_joints),
                                    (len(poses), len(model.joint_names))).copy()
    else:
        reference = model._configurations(reference_joints, 'reference_joints')
        if len(reference) != len(poses):
            raise ValueError('reference_joints must contain one full state per target')
    for name, value in grip.items():
        reference[:, model.joint_names.index(name)] = value
    with model._lock:
        ik = model._cuda_kinematics().ik(
            poses, retry_configs=retry_configs, num_retries=budget,
            joint_limits=joint_limits, solver_options=solver_options)
    return check_ik_collision(model, ik, reference, env, joint_limits=joint_limits,
                              gripper=grip, num_solutions=num_solutions)


def check_ik_collision(model, ik, reference, env, *, joint_limits=None, gripper=None, num_solutions=None, state_check=None):
    """Compose full states and screen one compact candidate batch using VAMP SIMD."""
    indices = [model.joint_names.index(name) for name in ik.joint_names]
    full = np.repeat(reference[:, None, :], ik.solutions.shape[1], axis=1)
    full[:, :, indices] = ik.solutions
    # Do not clamp a returned solution: doing so would change its achieved pose.
    # Match configuration()'s handling of float32 publication boundaries.
    low, high = model._configuration_bounds()
    within = np.isfinite(full).all(axis=-1) & (full >= low).all(axis=-1) & (full <= high).all(axis=-1)
    if joint_limits is not None:
        limits = np.asarray(joint_limits, dtype=np.float64)
        low = np.minimum(limits[:, 0], limits[:, 0].astype(np.float32))
        high = np.maximum(limits[:, 1], limits[:, 1].astype(np.float32))
        within &= (ik.solutions >= low).all(axis=-1) & (ik.solutions <= high).all(axis=-1)
    eligible = ik.converged & within
    checked = np.zeros(eligible.shape, dtype=bool)
    free = np.zeros(eligible.shape, dtype=bool)
    if eligible.any():
        states = np.ascontiguousarray(full[eligible])  # Independent compact (K,D) batch.
        verdict = np.asarray(model._validate(states, env) if state_check is None else
                             state_check(states, np.nonzero(eligible)[0]))
        if verdict.shape != (len(states),) or verdict.dtype != np.dtype(bool):
            raise RuntimeError('Native collision checker returned an invalid boolean batch')
        checked[eligible] = True
        free[eligible] = verdict
    selected = None if num_solutions is None else select_solutions(
        eligible & checked & free, num_solutions, model._cuda_kinematics().torch)
    return CollisionIKResult(ik, model.joint_names, full, gripper or {}, within, checked, free,
                             num_solutions, selected)
