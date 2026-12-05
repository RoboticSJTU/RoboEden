"""Batched warm-start IK tracking with native state and motion collision checks."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .ik_collision import candidate_budget, check_ik_collision, select_solutions
from .kinematics import target_matrices


@dataclass(frozen=True)
class IKTrackResult:
    """Per-group/retry diagnostics and globally selected complete trajectories.

    failed_configurations is (B,R,J): first rejected state per track, or its
    start for start_collision. Successful tracks remain NaN; not an executable path.
    """
    joint_names: tuple[str, ...]
    trajectories: np.ndarray
    completed_steps: np.ndarray
    failure_reasons: np.ndarray
    err_pos: np.ndarray
    err_rot: np.ndarray
    selected: np.ndarray
    num_solutions: int | None
    device: str
    failed_configurations: np.ndarray | None = None

    def __post_init__(self):
        # Preserve positional construction compatibility; successful tracks have
        # no failed state. This diagnostic is never part of an accepted path.
        if self.failed_configurations is None:
            shape = (*self.completed_steps.shape, self.trajectories.shape[-1])
            object.__setattr__(self, 'failed_configurations', np.full(shape, np.nan))

    @property
    def valid(self) -> np.ndarray:
        complete = self.completed_steps == self.trajectories.shape[2] - 1
        return complete & (self.failure_reasons == '') & self.selected

    @property
    def valid_indices(self) -> np.ndarray:
        return np.argwhere(self.valid)

    @property
    def valid_trajectories(self) -> np.ndarray:
        return self.trajectories[self.valid]


def track_batch(model, target_poses, start, environment, *, num_solutions, num_retries,
                retry_configs, max_joint_step, joint_limits, solver_options, environments=None):
    targets = np.asarray(target_poses, dtype=np.float64)
    if targets.ndim != 4 or targets.shape[2:] != (4, 4) or targets.shape[1] == 0:
        raise ValueError('target_poses must have shape (B,K,4,4) with K > 0')
    groups, steps = targets.shape[:2]
    targets = target_matrices(targets.reshape(-1, 4, 4)).reshape(groups, steps, 4, 4)
    retries = candidate_budget(num_retries, num_solutions, groups)
    if isinstance(start, Mapping) or np.asarray(start).ndim == 1:
        starts = np.broadcast_to(model.configuration(start), (groups, len(model.joint_names))).copy()
    else:
        starts = model._configurations(start, 'start')
        if len(starts) != groups:
            raise ValueError('start must have one full state per target group')
    gpu = model._cuda_kinematics()
    indices = np.array([model.joint_names.index(name) for name in gpu.joint_names], dtype=int)
    if not len(indices):
        raise ValueError('Published end effector has no active IK joints')
    gripper = model.registry.models.get(f'{model.spec.robot_id}/gripper')
    if gripper is not None and set(gripper.joint_names) & set(gpu.joint_names):
        raise ValueError('Published IK chain includes gripper joints; fixed gripper tracking is unsupported')
    step_limit = np.asarray(max_joint_step, dtype=np.float64)
    if step_limit.ndim == 0:
        step_limit = np.full(len(indices), step_limit)
    if step_limit.shape != (len(indices),) or not np.isfinite(step_limit).all() or np.any(step_limit <= 0):
        raise ValueError('max_joint_step must be positive finite scalar or (A,) array')

    # Validate solver options, requested limits and start seeds even for B=0 or
    # colliding starts; no target solve or point-cloud rebuild occurs here.
    gpu.ik(np.empty((0, 4, 4)), retry_configs=starts[:, indices] if groups else None,
                 num_retries=1, joint_limits=joint_limits, solver_options=solver_options)
    if retry_configs is None:
        limits = gpu.limits if joint_limits is None else np.asarray(joint_limits, dtype=np.float64)
        low = np.maximum(starts[:, indices] - step_limit, limits[:, 0])
        high = np.minimum(starts[:, indices] + step_limit, limits[:, 1])
        torch = gpu.torch
        lower = torch.tensor(low, device=gpu.device, dtype=torch.float32)[:, None, :]
        span = torch.tensor(high - low, device=gpu.device, dtype=torch.float32)[:, None, :]
        seeds = (lower + torch.rand((groups, retries, len(indices)), device=gpu.device) * span).cpu().numpy()
        seeds[:, 0] = starts[:, indices]
    else:
        seeds = np.asarray(retry_configs, dtype=np.float64)
        if seeds.ndim == 2:
            seeds = np.broadcast_to(seeds, (groups, *seeds.shape)).copy()
        if seeds.ndim != 3 or seeds.shape[0] != groups:
            raise ValueError('retry_configs must have shape (R,A) or (B,R,A)')
        # Use the shared native adapter's shape/finite/bounds validation without
        # solving. Flattening here keeps the validation independent of B.
        gpu.ik(np.empty((0, 4, 4)), retry_configs=seeds.reshape(-1, seeds.shape[-1]) if groups else seeds,
                     num_retries=num_retries, joint_limits=joint_limits, solver_options=solver_options)
        retries = seeds.shape[1]

    shape = (groups, retries)
    paths = np.full((*shape, steps + 1, len(model.joint_names)), np.nan, dtype=np.float32)
    paths[:, :, 0] = starts[:, None, :]
    completed = np.zeros(shape, dtype=np.int64)
    reasons = np.full(shape, '', dtype='<U24')
    failed_configurations = np.full((*shape, len(model.joint_names)), np.nan)
    err_pos = np.full((*shape, steps), np.nan, dtype=np.float32)
    err_rot = np.full_like(err_pos, np.nan)
    def route(ids, operation):
        if environments is None:
            return operation(slice(None), environment)
        owners = owner_ids[ids]
        values = np.empty(len(ids), dtype=bool)
        for owner in np.unique(owners):
            take = np.flatnonzero(owners == owner)
            values[take] = operation(take, unique_envs[owner])
        return values

    if environments is not None:
        # Native contexts are opaque. Group by identity, not geometric similarity.
        unique_envs = {}
        owner_ids = np.array([id(env) for env in environments], dtype=np.intp)
        unique_envs.update(zip(owner_ids, environments))

    def check_states(states, ids):
        return route(ids, lambda take, env: model._validate(states[take], env))

    start_valid = check_states(starts, np.arange(groups))
    active = np.broadcast_to(start_valid[:, None], shape).copy()
    reasons[~active] = 'start_collision'
    failed_configurations[~active] = np.broadcast_to(starts[:, None, :], failed_configurations.shape)[~active]

    for step in range(steps):
        if not active.any():
            break
        if step == 0:
            group_ids = np.flatnonzero(start_valid)
            raw = gpu.ik(targets[group_ids, step], retry_configs=seeds[group_ids],
                               num_retries=retries, joint_limits=joint_limits, solver_options=solver_options)
            refs = starts[group_ids]
            raw_groups = group_ids
            rows = np.repeat(group_ids, retries)
            columns = np.tile(np.arange(retries), len(group_ids))
        else:
            rows, columns = np.nonzero(active)
            previous = paths[rows, columns, step]
            raw = gpu.ik(targets[rows, step], retry_configs=previous[:, None, indices],
                               num_retries=1, joint_limits=joint_limits, solver_options=solver_options)
            refs = previous
            raw_groups = rows
        result = check_ik_collision(model, raw, refs, environment, joint_limits=joint_limits,
                                    state_check=lambda states, index: check_states(states, raw_groups[index]))
        states = result.solutions.reshape(-1, len(model.joint_names))
        err_pos[rows, columns, step] = raw.err_pos.ravel()
        err_rot[rows, columns, step] = raw.err_rot.ravel()
        previous = paths[rows, columns, step]
        step_reasons = np.full(len(rows), '', dtype='<U24')
        for failed, reason in [
            (~raw.converged.ravel(), 'ik_not_converged'),
            (~result.within_limits.ravel(), 'joint_limits'),
            (~result.collision_free.ravel(), 'state_collision'),
            (np.any(np.abs(states[:, indices]-previous[:, indices]) > step_limit, axis=1), 'joint_step'),
        ]:
            step_reasons[(step_reasons == '') & failed] = reason
        eligible = np.flatnonzero(step_reasons == '')
        if len(eligible):
            valid = route(rows[eligible], lambda take, env: np.asarray(env.validate_motions(
                previous[eligible[take]], states[eligible[take]]).valid, dtype=bool))
            step_reasons[eligible[~valid]] = 'motion_collision'
        accepted = step_reasons == ''
        failed_configurations[rows[~accepted], columns[~accepted]] = states[~accepted]
        reasons[rows, columns] = step_reasons
        active[rows, columns] = accepted
        paths[rows[accepted], columns[accepted], step+1] = states[accepted]
        completed[rows[accepted], columns[accepted]] += 1

    selected = select_solutions(active, num_solutions, gpu.torch)
    return IKTrackResult(model.joint_names, paths, completed, reasons, err_pos, err_rot,
                         selected, num_solutions, str(gpu.device), failed_configurations)
