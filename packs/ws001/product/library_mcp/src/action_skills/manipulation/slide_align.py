"""Plan a frictional corner contact, supported turn and straight withdrawal."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ._motion import compile_segments, planning_snapshot


def _candidates(g, settings, spacing):
    """Push through a vertical side face above support, then back away and lift.

    For distributed support friction, the predicted center velocity follows
    force and the angular velocity follows its moment about the center. This
    parameterizes a *compressive* side stroke for each edge and lever, so the
    desired turn does not depend on downward pad friction.
    """
    center, goal, up = g["center"], g["target_center"], g["up"]
    shift = goal - center
    shift = shift - (shift @ up) * up
    yaw = g["yaw"]
    moment = (g["half_length"] ** 2 + g["half_width"] ** 2) / 3
    n = max(4, int(np.ceil((np.linalg.norm(shift) + g["half_length"] * abs(yaw)) / spacing)))
    fractions = np.linspace(0, 1, n + 1)
    rotations = Rotation.from_rotvec(fractions[:, None] * yaw * up)
    mid_rotations = Rotation.from_rotvec((fractions[:-1] + .5 / n)[:, None] * yaw * up)
    # Mean body-frame displacement that would arrive at this root-frame site.
    mean_rotation = mid_rotations.as_matrix().mean(axis=0)
    body_shift = np.linalg.solve(mean_rotation, shift)
    tip_z = g["bottom"] + settings.support_clearance_m
    if tip_z >= g["top"] - .003:
        return
    tcp_z = tip_z + settings.fingertip_beyond_tcp_m
    lift_steps = max(2, int(np.ceil(settings.approach_m / spacing)))
    heights = np.linspace(settings.approach_m, 0., lift_steps + 1)
    for tangent, normal, span, half_depth in (
        (g["long_axis"], g["short_axis"], g["half_length"], g["half_width"]),
        (g["short_axis"], g["long_axis"], g["half_width"], g["half_length"]),
    ):
        limit = span - settings.pad_half_span_m - .003
        if limit <= 0:
            continue
        for side in (-1, 1):
            outward = side * normal
            inward = -outward
            needed = float(body_shift @ inward)
            skew = float(np.clip(body_shift @ tangent / max(.025, needed), -.35, .35))
            force = inward + skew * tangent
            torque_per_length = np.cross(tangent, force) @ up
            edge_moment = np.cross(half_depth * outward, force) @ up
            required = (moment * yaw / max(.006, needed) - edge_moment) / torque_per_length
            for along in np.unique(np.clip([required, -limit, limit], -limit, limit)):
                arm = along * tangent + half_depth * outward
                torque = np.cross(arm, force) @ up
                if abs(yaw) > .015:
                    if abs(torque) < 1e-5:
                        continue
                    travel = moment * yaw / torque
                else:
                    travel = needed
                if travel <= .001 or travel > max(.10, 1.4 * np.linalg.norm(shift)):
                    continue
                velocities = mid_rotations.apply(force) * (travel / n)
                centers = np.vstack((center, center + np.cumsum(velocities, axis=0)))
                pad_center = arm + (settings.pad_half_thickness_m - settings.side_preload_m) * outward
                p = centers + rotations.apply(pad_center)
                p += (tcp_z - p @ up)[:, None] * up
                final_out = rotations[-1].apply(outward)
                prediction = dict(center=centers[-1].tolist(), yaw_rad=float(yaw),
                                  error_m=float(np.linalg.norm(centers[-1] - goal)),
                                  edge_coordinate_m=float(along), side_travel_m=float(travel),
                                  support_clearance_m=float(settings.support_clearance_m))
                for sign in (-1, 1):
                    x = sign * outward
                    rotation = np.column_stack((x, np.cross(-up, x), -up))
                    sweep = np.tile(np.eye(4), (len(fractions), 1, 1))
                    sweep[:, :3, :3] = rotations.as_matrix() @ rotation
                    sweep[:, :3, 3] = p
                    descent = np.tile(sweep[0], (len(heights), 1, 1))
                    descent[:, :3, 3] += heights[:, None] * up + settings.side_standoff_m * outward
                    entry = np.tile(sweep[0], (2, 1, 1))
                    entry[0, :3, 3] += .5 * settings.side_standoff_m * outward
                    approach = np.concatenate((descent, entry))
                    retreat = np.tile(sweep[-1], (len(heights) + 2, 1, 1))
                    retreat[1, :3, 3] += .5 * settings.side_standoff_m * final_out
                    retreat[2:, :3, 3] += heights[::-1, None] * up + settings.side_standoff_m * final_out
                    yield approach, sweep, retreat, prediction, centers


def _stationary_points(scene, points, g):
    # Box/visibility filtering can leave the outermost fused voxel layer off
    # the target mask. Include close rows in its observed above-support prism.
    tree = cKDTree(points)
    nearest = tree.query(points, k=2)[0][:, 1]
    pitch = np.median(nearest[nearest > 1e-6])
    distance = tree.query(scene, distance_upper_bound=pitch * 2.3)[0]
    offset = scene - g["center"]
    height = scene @ g["up"]
    rim = ((distance <= pitch * 2.3)
           & (abs(offset @ g["long_axis"]) <= g["half_length"] + pitch)
           & (abs(offset @ g["short_axis"]) <= g["half_width"] + pitch)
           & (height > g["bottom"] + .003)
           & (height <= g["top"] + pitch))
    return scene[~((distance <= 1e-6) | rim)]


def _obstructed(g, obstacles, centers):
    # Only above-support returns can obstruct the object's horizontal footprint.
    up, center, goal = g["up"], g["center"], g["target_center"]
    above = obstacles @ up
    relevant = obstacles[(above > g["bottom"] + .004) & (above < g["top"] + .003)]
    for f, position in zip(np.linspace(0, 1, len(centers)), centers):
        offset = relevant - position
        rot = Rotation.from_rotvec(g["yaw"] * f * up)
        long, short = rot.apply([g["long_axis"], g["short_axis"]])
        if np.any((abs(offset @ long) < g["half_length"] - .002)
                  & (abs(offset @ short) < g["half_width"] - .002)):
            return True
    return False


def plan_slide(controller, request):
    from .slide_geometry import slide_geometry
    snapshot, _, points, environment, _ = controller.acquire_target(request)
    if len(points) < 8:
        return None, dict(reason="target_depth_insufficient")
    g = slide_geometry(snapshot, environment.pointcloud, points, request.reference_hints, request.destination_hints)
    diagnostic = {key: np.asarray(value).tolist() for key, value in g.items()}
    spacing = controller.motion_settings["track_spacing_m"]
    obstacles = _stationary_points(environment.pointcloud, points, g)
    robot = controller.robot
    mp = robot.motion_planning
    q = planning_snapshot(robot, snapshot, "close").configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, q, context=environment.context):
        return None, dict(reason="no_initial_finger_connection")
    profile = robot.get_parameters()
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    gripper = {name: float(q[robot.joint_names.index(name)]) for name in fingers}
    # The table and every other object remain in the contact context.
    contact = mp.prepare_context(pointcloud=obstacles, point_radius=environment.point_radius)
    paths = [path for path in _candidates(g, controller.settings, spacing)
             if not _obstructed(g, obstacles, path[4])]
    if not paths:
        return None, dict(reason="no_clear_supported_side_stroke", geometry=diagnostic)
    ik = mp.ik(np.array([path[0][0] for path in paths]), gripper=gripper,
               reference_joints=q, num_retries=5, context=environment.context)
    if not len(ik.valid_indices):
        return None, dict(reason="no_slide_hover_ik", geometry=diagnostic)
    estimates = [path[3] for path in paths]
    response_error = np.array([estimates[i]["error_m"] for i in ik.valid_indices[:, 0]])
    order = np.lexsort((np.linalg.norm(ik.valid_solutions - q, axis=1), response_error))
    failure_counts = {}
    for index in order:
        hover = ik.valid_solutions[index]
        approach, sweep, retreat, _, _ = paths[int(ik.valid_indices[index, 0])]
        targets = np.concatenate((approach[1:], sweep[1:], retreat[1:]))
        track = mp.ik_track(targets[None], hover, num_retries=1, context=contact)
        if not len(track.valid_indices):
            reason = str(track.failure_reasons.flat[0])
            failure_counts[reason] = failure_counts.get(reason, 0) + 1
            continue
        plans = mp.plan_trajectory(q, hover[None], context=environment.context, lock_joints=fingers,
                                   time_limit=1, config_path=controller.config_path)
        if not len(plans.trajectories):
            failure_counts["transit"] = failure_counts.get("transit", 0) + 1
            continue
        group, retry = track.valid_indices[0]
        path = track.trajectories[group, retry]
        a = len(approach)
        b = a + len(sweep) - 1
        segments = [("close_empty_hand", q[None], 0., 15), ("transit", plans.trajectories[0], 0., 0),
                    ("side_contact", path[:a], 0., 8), ("supported_slide", path[a:b], 0., 8),
                    ("withdraw", path[b:], 0., 0)]
        return segments, dict(geometry=diagnostic, source_observation_id=snapshot.observation_id,
                              selected_candidate=int(ik.valid_indices[index, 0]),
                              predicted_slide=estimates[int(ik.valid_indices[index, 0])])
    return None, dict(reason="no_connected_slide_path", rejected=failure_counts, geometry=diagnostic)


def slide_align_on_surface(controller, request):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_gripper_required")
    controller.set_phase("slide_planning")
    segments, diagnostic = plan_slide(controller, request)
    controller.log.record("planning", diagnostic)
    if segments is None:
        return dict(status="not_executed", **diagnostic)
    commands, phases = compile_segments(controller, segments)
    end = segments[-1][1][-1]
    return controller.execute_trajectory(commands, phases, final_joints=end,
                                        final_eef=controller.robot.motion_planning.eefk(end[None])[0])
