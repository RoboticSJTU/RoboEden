"""Plan a lift from a theoretical grasp endpoint using the initial scene."""

import numpy as np
from .motion import translation_tracks, track_exit_directions


def plan_lift(robot, start, pointcloud, attachment, *, distance_m, track_spacing_m, directions, point_radius, query_radius_range):
    mp = robot.motion_planning
    context = mp.prepare_context(
        pointcloud=pointcloud,
        point_radius=point_radius,
        query_radius_range=query_radius_range,
        attachment=attachment,
    )
    if distance_m == 0:
        return dict(path=np.asarray(start)[None], context=context), dict(distance_m=0.0)
    steps = max(1, int(np.ceil(distance_m / track_spacing_m)))
    targets = translation_tracks(mp.eefk(np.asarray(start)[None])[0], directions, distance_m, steps)
    track, seed_batches = track_exit_directions(mp, targets, start, context)
    indices = track.valid_indices
    info = dict(distance_m=distance_m, direction_count=len(directions), seed_batches=seed_batches)
    if not len(indices):
        return None, dict(info, reason="no_lift_path", failures=track.failure_reasons.tolist())
    # Groups are ordered by tilt: prefer vertical when it has a complete track.
    group, retry = indices[0]
    info.update(direction_root=directions[group].tolist())
    return dict(path=track.trajectories[group, retry], context=context), info
