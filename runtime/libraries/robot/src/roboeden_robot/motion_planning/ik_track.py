"""Batched warm-start IK tracking with native state and motion collision checks."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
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
            object.__setattr__(self, "failed_configurations", np.full(shape, np.nan))

    @property
    def valid(self) -> np.ndarray:
        complete = self.completed_steps == self.trajectories.shape[2] - 1
        return complete & (self.failure_reasons == "") & self.selected

    @property
    def valid_indices(self) -> np.ndarray:
        return np.argwhere(self.valid)

    @property
    def valid_trajectories(self) -> np.ndarray:
        return self.trajectories[self.valid]


def _single_fr3_track(model, targets, start, environment, step_limit):
    """Try the local solver on one warm-start track, preserving VAMP validation."""
    from .drawer import extension_for

    extension = extension_for(model)
    if extension is None:
        return None
    from scipy.spatial.transform import Rotation

    low, high = model._configuration_bounds()
    path = np.empty((len(targets) + 1, len(start)), dtype=np.float32)
    path[0] = start
    pos, rot = np.empty((2, len(targets)), dtype=np.float32)
    for i, target in enumerate(np.ascontiguousarray(targets, dtype=np.float64)):
        q = path[i + 1]
        q[:] = path[i]
        if not extension.solve(target, q, low, high):
            return None
        if (
            not np.isfinite(q).all()
            or np.any(q < low)
            or np.any(q > high)
            or np.any(abs(q[:7] - path[i, :7]) > step_limit)
            or not np.array_equal(q[7:], start[7:])
        ):
            return None
        pose = model.native.eefk(q)
        pos[i] = np.linalg.norm(target[:3, 3] - pose[:3, 3])
        rot[i] = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).magnitude()
        if not (pos[i] < 0.0002 and rot[i] < 0.002):
            return None
    if not model._validate_trajectories([path], environment)[0].valid:
        return None
    return IKTrackResult(
        model.joint_names,
        path[None, None],
        np.array([[len(targets)]]),
        np.array([[""]], dtype="<U24"),
        pos[None, None],
        rot[None, None],
        np.ones((1, 1), bool),
        None,
        "cpu",
    )


def track_batch(
    model,
    target_poses,
    start,
    environment,
    *,
    num_solutions,
    num_retries,
    retry_configs,
    max_joint_step,
    joint_limits,
    solver_options,
    environments=None,
    read_only=False,
):
    targets = np.asarray(target_poses, dtype=np.float64)
    if targets.ndim != 4 or targets.shape[2:] != (4, 4) or targets.shape[1] == 0:
        raise ValueError("target_poses must have shape (B,K,4,4) with K > 0")
    groups, steps = targets.shape[:2]
    targets = target_matrices(targets.reshape(-1, 4, 4)).reshape(groups, steps, 4, 4)
    retries = candidate_budget(num_retries, num_solutions, groups)
    if isinstance(start, Mapping) or np.asarray(start).ndim == 1:
        starts = np.broadcast_to(model.configuration(start), (groups, len(model.joint_names))).copy()
    else:
        starts = model._configurations(start, "start")
        if len(starts) != groups:
            raise ValueError("start must have one full state per target group")
    gpu = model._cuda_kinematics()
    indices = np.array([model.joint_names.index(name) for name in gpu.joint_names], dtype=int)
    if not len(indices):
        raise ValueError("Published end effector has no active IK joints")
    gripper = model.registry.models.get(f"{model.spec.robot_id}/gripper")
    if gripper is not None and set(gripper.joint_names) & set(gpu.joint_names):
        raise ValueError(
            "Published IK chain includes gripper joints; fixed gripper tracking is unsupported"
        )
    step_limit = np.asarray(max_joint_step, dtype=np.float64)
    if step_limit.ndim == 0:
        step_limit = np.full(len(indices), step_limit)
    if (
        step_limit.shape != (len(indices),)
        or not np.isfinite(step_limit).all()
        or np.any(step_limit <= 0)
    ):
        raise ValueError("max_joint_step must be positive finite scalar or (A,) array")

    # Validate solver options, requested limits and start seeds even for B=0 or
    # colliding starts; no target solve or point-cloud rebuild occurs here.
    gpu.ik(
        np.empty((0, 4, 4)),
        retry_configs=starts[:, indices] if groups else None,
        num_retries=1,
        joint_limits=joint_limits,
        solver_options=solver_options,
    )
    if (
        groups == retries == 1
        and retry_configs is None
        and num_solutions is None
        and solver_options is None
        and joint_limits is None
        and np.array_equal(indices, np.arange(7))
    ):
        single = _single_fr3_track(
            model,
            targets[0],
            starts[0],
            environments[0] if environments is not None else environment,
            step_limit,
        )
        if single is not None:
            return single
    if retry_configs is None:
        limits = gpu.limits if joint_limits is None else np.asarray(joint_limits, dtype=np.float64)
        low = np.maximum(starts[:, indices] - step_limit, limits[:, 0])
        high = np.minimum(starts[:, indices] + step_limit, limits[:, 1])
        torch = gpu.torch
        lower = torch.tensor(low, device=gpu.device, dtype=torch.float32)[:, None, :]
        span = torch.tensor(high - low, device=gpu.device, dtype=torch.float32)[:, None, :]
        seeds = (
            (lower + torch.rand((groups, retries, len(indices)), device=gpu.device) * span).cpu().numpy()
        )
        seeds[:, 0] = starts[:, indices]
    else:
        seeds = np.asarray(retry_configs, dtype=np.float64)
        if seeds.ndim == 2:
            seeds = np.broadcast_to(seeds, (groups, *seeds.shape)).copy()
        if seeds.ndim != 3 or seeds.shape[0] != groups:
            raise ValueError("retry_configs must have shape (R,A) or (B,R,A)")
        # Use the shared native adapter's shape/finite/bounds validation without
        # solving. Flattening here keeps the validation independent of B.
        gpu.ik(
            np.empty((0, 4, 4)),
            retry_configs=seeds.reshape(-1, seeds.shape[-1]) if groups else seeds,
            num_retries=num_retries,
            joint_limits=joint_limits,
            solver_options=solver_options,
        )
        retries = seeds.shape[1]

    shape = (groups, retries)
    paths = np.full((*shape, steps + 1, len(model.joint_names)), np.nan, dtype=np.float32)
    paths[:, :, 0] = starts[:, None, :]
    completed = np.zeros(shape, dtype=np.int64)
    reasons = np.full(shape, "", dtype="<U24")
    failed_configurations = np.full((*shape, len(model.joint_names)), np.nan)
    err_pos = np.full((*shape, steps), np.nan, dtype=np.float32)
    err_rot = np.full_like(err_pos, np.nan)

    def route(ids, operation):
        # A native payload context owns a mutable posed-sphere buffer. Keep all
        # rows for that context in one job. Share only read-only geometry.
        if environments is None:
            if not read_only or len(ids) < 16:
                return operation(slice(None), environment)
            partitions = [(np.arange(len(ids)), environment)]
        else:
            owners = owner_ids[ids]
            partitions = [(np.flatnonzero(owners == key), unique_envs[key]) for key in np.unique(owners)]
        jobs = []
        for take, env in partitions:
            count = min(8, len(take) // 8) if read_only else 1
            if count < 2:
                jobs.append((take, env))
            else:
                # Split only at full SIMD blocks. Keep lane order and one tail.
                breaks = np.arange(1, count) * (len(take) // 8) // count * 8
                jobs.extend((chunk, env) for chunk in np.split(take, breaks))
        values = np.empty(len(ids), dtype=bool)
        if len(jobs) > 1 and len(ids) >= 16:
            work = [(take, workers.submit(operation, take, env)) for take, env in jobs]
            for take, future in work:
                values[take] = future.result()
        else:
            for take, env in jobs:
                values[take] = operation(take, env)
        return values

    if environments is not None:
        # Native contexts are opaque. Group by identity, not geometric similarity.
        unique_envs = {}
        owner_ids = np.array([id(env) for env in environments], dtype=np.intp)
        unique_envs.update(zip(owner_ids, environments))

    def check_states(states, ids):
        return route(ids, lambda take, env: model._validate(states[take], env))

    # Reuse CPU workers across steps. The caller holds the planning lock
    # until every native query completes, including on exception.
    with ThreadPoolExecutor(max_workers=8) as workers, ThreadPoolExecutor(max_workers=1) as motion:
        ahead = None
        # Different rays often start at the same state in the same context.
        # Keep a separate key for every context, even with identical joints.
        if groups >= 16:
            keys = starts.view(np.uint32)
            if environments is not None:
                keys = np.column_stack((owner_ids, keys))
            _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            start_valid = check_states(starts[first], first)[inverse.reshape(-1)]
        else:
            start_valid = check_states(starts, np.arange(groups))
        active = np.broadcast_to(start_valid[:, None], shape).copy()
        reasons[~active] = "start_collision"
        failed_configurations[~active] = np.broadcast_to(
            starts[:, None, :], failed_configurations.shape
        )[~active]

        for step in range(steps):
            if not active.any():
                break
            if step == 0:
                group_ids = np.flatnonzero(start_valid)
                raw = gpu.ik(
                    targets[group_ids, step],
                    retry_configs=seeds[group_ids],
                    num_retries=retries,
                    joint_limits=joint_limits,
                    solver_options=solver_options,
                )
                refs = starts[group_ids]
                raw_groups = group_ids
                rows = np.repeat(group_ids, retries)
                columns = np.tile(np.arange(retries), len(group_ids))
            else:
                rows, columns = np.nonzero(active)
                previous = paths[rows, columns, step]
                if ahead is None:
                    raw = gpu.ik(
                        targets[rows, step],
                        retry_configs=previous[:, None, indices],
                        num_retries=1,
                        joint_limits=joint_limits,
                        solver_options=solver_options,
                    )
                else:
                    raw, ahead = ahead, None
                refs = previous
                raw_groups = rows
            result = check_ik_collision(
                model,
                raw,
                refs,
                environment,
                joint_limits=joint_limits,
                state_check=lambda states, index: check_states(states, raw_groups[index]),
            )
            states = result.solutions.reshape(-1, len(model.joint_names))
            err_pos[rows, columns, step] = raw.err_pos.ravel()
            err_rot[rows, columns, step] = raw.err_rot.ravel()
            previous = paths[rows, columns, step]
            step_reasons = np.full(len(rows), "", dtype="<U24")
            for failed, reason in [
                (~raw.converged.ravel(), "ik_not_converged"),
                (~result.within_limits.ravel(), "joint_limits"),
                (~result.collision_free.ravel(), "state_collision"),
                (
                    np.any(np.abs(states[:, indices] - previous[:, indices]) > step_limit, axis=1),
                    "joint_step",
                ),
            ]:
                step_reasons[(step_reasons == "") & failed] = reason
            eligible = np.flatnonzero(step_reasons == "")
            if len(eligible):

                def segment_check(take, env):
                    batch = eligible[take]
                    return np.asarray(
                        env.validate_motions(previous[batch], states[batch]).valid, dtype=bool
                    )

                # Overlap CPU segment validation with one warm-start CUDA step.
                # Never commit a speculative solve across a rejected segment:
                # batch membership can affect convergence and numerical results.
                if (
                    step + 1 < steps
                    and len(eligible) >= 16
                    and solver_options is None
                    and joint_limits is None
                ):
                    pending = motion.submit(route, rows[eligible], segment_check)
                    try:
                        ahead = gpu.ik(
                            targets[rows[eligible], step + 1],
                            retry_configs=states[eligible][:, None, indices],
                            num_retries=1,
                            joint_limits=None,
                            solver_options=None,
                        )
                    except (RuntimeError, ValueError):
                        # A rejected row might cause a speculative solver failure.
                        # Propagate real failures when the batch did not shrink.
                        valid = pending.result()
                        if valid.all():
                            raise
                    else:
                        valid = pending.result()
                    if not valid.all():
                        ahead = None
                else:
                    valid = route(rows[eligible], segment_check)
                step_reasons[eligible[~valid]] = "motion_collision"
            accepted = step_reasons == ""
            failed_configurations[rows[~accepted], columns[~accepted]] = states[~accepted]
            reasons[rows, columns] = step_reasons
            active[rows, columns] = accepted
            paths[rows[accepted], columns[accepted], step + 1] = states[accepted]
            completed[rows[accepted], columns[accepted]] += 1

    selected = select_solutions(active, num_solutions, gpu.torch)
    return IKTrackResult(
        model.joint_names,
        paths,
        completed,
        reasons,
        err_pos,
        err_rot,
        selected,
        num_solutions,
        str(gpu.device),
        failed_configurations,
    )
