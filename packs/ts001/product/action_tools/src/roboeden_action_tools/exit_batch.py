"""Bounded batches of terminal Cartesian tracks, with one collision world per endpoint."""

import numpy as np
from .motion import translation_tracks


def select_exit(mp, ranked, prepare, directions, distance, spacing, *, width, timing, label):
    """Return the first complete path in rank order in the current seed pass.

    prepare(key) returns (start, context, metadata). Geometry is reused across
    seeds within a window, never across different endpoints or observations.
    """
    steps = max(1, int(np.ceil(distance / spacing)))
    rays = len(directions)
    batches = []
    rejected = 0
    last_reasons = None
    for begin in range(0, len(ranked), width):
        keys = ranked[begin:begin + width] if distance else ranked[begin:begin + 1]
        with timing.measure(label + "_prepare", batch_size=len(keys)):
            prepared = [prepare(key) for key in keys]
            starts = np.stack([entry[0] for entry in prepared])
            if not distance:
                return (keys[0], starts[:1], *prepared[0][1:]), dict(distance_m=0., batches=batches)
            poses = mp.eefk(starts)
            grids = np.stack([translation_tracks(p, directions, distance, steps) for p in poses])
        pending = list(range(len(keys)))
        track_targets = grids.reshape(-1, steps, 4, 4)
        track_starts = np.repeat(starts, rays, axis=0)
        contexts = [entry[1] for entry in prepared for _ in directions]
        for seeds in (1, 12):
            groups = len(track_starts)
            track = timing.call(label, mp.ik_track, track_targets, track_starts,
                                group_contexts=contexts, num_retries=seeds, batch_size=groups)
            batches.append(dict(endpoints=len(pending), directions=rays, seeds=seeds))
            valid = track.valid_indices
            if len(valid):
                group, retry = valid[0]
                slot, ray = divmod(int(group), rays)
                i = pending[slot]
                return (keys[i], track.trajectories[group, retry], *prepared[i][1:]), dict(
                    distance_m=distance, direction_count=rays, direction_root=directions[ray].tolist(),
                    seed_batches=[1] if seeds == 1 else [1, 12], batches=batches,
                    preceding_rejected=rejected + slot)
            reasons = track.failure_reasons.reshape(len(pending), rays, -1)
            last_reasons = reasons
            if seeds == 1:
                surviving = [i for i, reason in enumerate(reasons) if not np.all(reason == "start_collision")]
                if not surviving:
                    break
                if len(surviving) != len(pending):
                    # Only a removed endpoint changes retry inputs. Keep the
                    # same ray ordering, contexts and seeds for the survivors.
                    pending = [pending[i] for i in surviving]
                    track_targets = grids[pending].reshape(-1, steps, 4, 4)
                    track_starts = np.repeat(starts[pending], rays, axis=0)
                    contexts = [prepared[i][1] for i in pending for _ in directions]
        rejected += len(keys)
    failures = {}
    if last_reasons is not None:
        names, counts = np.unique(last_reasons, return_counts=True)
        failures = {str(name): int(count) for name, count in zip(names, counts)}
    return None, dict(batches=batches, preceding_rejected=rejected, failures=failures)
