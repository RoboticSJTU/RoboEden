"""Plan a lift from a theoretical grasp endpoint using the initial scene."""

import numpy as np


def plan_lift(robot, start, pointcloud, attachment, *, distance_m, motion, point_radius, query_radius_range):
    mp = robot.motion_planning
    context = mp.prepare_context(
        pointcloud=pointcloud,
        point_radius=point_radius,
        query_radius_range=query_radius_range,
        attachment=attachment,
    )
    if distance_m == 0:
        return dict(path=np.asarray(start)[None], context=context), dict(distance_m=0.0)
    steps = max(1, int(np.ceil(distance_m / motion["track_spacing_m"])))
    targets = np.repeat(mp.eefk(np.asarray(start)[None]), steps, axis=0)
    targets[:, :3, 3] += np.linspace(0, distance_m, steps + 1)[1:, None] * motion["up"]
    track = mp.ik_track(targets[None], start, num_retries=12, context=context)
    if not len(track.valid_trajectories):
        return None, dict(reason="no_lift_path", failures=track.failure_reasons.tolist())
    return dict(path=track.valid_trajectories[0], context=context), dict(distance_m=distance_m)
