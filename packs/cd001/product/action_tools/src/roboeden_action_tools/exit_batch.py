"""Bounded batches of terminal Cartesian tracks, with one collision world per endpoint."""

import numpy as np
from .motion import translation_tracks


def _within_endpoint_bounds(states, bounds):
    joints, lower, upper = bounds
    arm = np.asarray(states)[:, joints]
    return np.all((arm >= lower) & (arm <= upper), axis=1)


def select_exit(mp, ranked, prepare, directions, distance, spacing, *, width, timing, label,
                endpoint_bounds=None, endpoint_cost=None):
    """Return the first complete path in rank order in the current seed pass.

    prepare(key) returns (start, context, metadata). Geometry is reused across
    seeds within a window, never across different endpoints or observations.
    """
    steps = max(1, int(np.ceil(distance / spacing)))
    batches = []
    rejected = 0
    last_failure = {}
    limit_rejections = 0
    for begin in range(0, len(ranked), width):
        keys = ranked[begin:begin + width] if distance else ranked[begin:begin + 1]
        with timing.measure(label + "_prepare", batch_size=len(keys)):
            prepared = [prepare(key) for key in keys]
            starts = np.stack([entry[0] for entry in prepared])
            if not distance:
                if endpoint_bounds is not None and not _within_endpoint_bounds(starts, endpoint_bounds)[0]:
                    limit_rejections += 1
                    continue
                return (keys[0], starts[:1], *prepared[0][1:]), dict(distance_m=0., batches=batches)
            poses = mp.eefk(starts)
            rays_by_pose = [directions(pose) if callable(directions) else directions for pose in poses]
            rays = len(rays_by_pose[0])
            grids = np.stack([translation_tracks(pose, rays_for_pose, distance, steps)
                              for pose, rays_for_pose in zip(poses, rays_by_pose)])
        pending = list(range(len(keys)))
        for seeds in (1, 12):
            if not pending:
                break
            groups = len(pending) * rays
            contexts = [prepared[i][1] for i in pending for _ in range(rays)]
            track = timing.call(label, mp.ik_track, grids[pending].reshape(groups, steps, 4, 4),
                                np.repeat(starts[pending], rays, axis=0), group_contexts=contexts,
                                num_retries=seeds, batch_size=groups)
            batches.append(dict(endpoints=len(pending), directions=rays, seeds=seeds))
            valid = track.valid_indices
            if len(valid) and endpoint_bounds is not None:
                valid = np.asarray(valid)
                ends = track.trajectories[valid[:, 0], valid[:, 1], -1]
                inside = _within_endpoint_bounds(ends, endpoint_bounds)
                limit_rejections += int(np.count_nonzero(~inside))
                valid = valid[inside]
            if len(valid):
                best = 0
                if endpoint_cost is not None:
                    valid = np.asarray(valid)
                    ends = track.trajectories[valid[:, 0], valid[:, 1], -1]
                    best = int(np.argmin(endpoint_cost(ends)))
                group, retry = valid[best]
                slot, ray = divmod(int(group), rays)
                i = pending[slot]
                return (keys[i], track.trajectories[group, retry], *prepared[i][1:]), dict(
                    distance_m=distance, direction_count=rays, direction_root=rays_by_pose[i][ray].tolist(),
                    seed_batches=[1] if seeds == 1 else [1, 12], batches=batches,
                    preceding_rejected=rejected + slot, endpoint_limit_rejections=limit_rejections)
            reasons = track.failure_reasons.reshape(len(pending), rays, -1)
            last_failure = dict(zip(*np.unique(reasons, return_counts=True)))
            last_failure = {str(k): int(v) for k, v in last_failure.items()}
            pending = [i for i, reason in zip(pending, reasons) if not np.all(reason == "start_collision")]
        rejected += len(keys)
    return None, dict(batches=batches, preceding_rejected=rejected, failures=last_failure,
                      endpoint_limit_rejections=limit_rejections)
