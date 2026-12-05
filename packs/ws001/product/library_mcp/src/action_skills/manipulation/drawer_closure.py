"""Press a protruding knob along its measured slide axis and withdraw an empty hand."""

import numpy as np
from scipy.spatial import cKDTree
from roboeden_action_tools.perception import mask_world_points

from .knob_drawer import drawer_geometry, finger_dict, poses
from .drawer_obstruction import DrawerObstruction
from ._motion import compile_segments, planning_snapshot


def panel_and_roof(snapshot, center, out, side, up, front):
    """Measure the moving front thickness and cabinet lip using raw RGB-D returns."""
    parts = []
    for frame in snapshot.images.values():
        mask = np.zeros(frame.depth.shape, dtype=bool)
        mask[::4, ::4] = True
        _, world = mask_world_points(frame, mask)
        points = (world - snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]
        lateral = (points - center) @ side
        points = points[abs(lateral) < .13]
        parts.append(points)
    points = np.vstack(parts)
    height = (points - center) @ up
    lateral = (points - center) @ side
    depth = (points - front) @ -out
    near = (depth > -.004) & (depth < .028) & (height > .01) & (height < .06)
    if near.sum() < 18:
        raise ValueError("moving_front_top_unobserved")
    top = np.quantile(height[near], .94)
    strip = near & (abs(height - top) < .0008)
    if strip.sum() < 12:
        raise ValueError("moving_front_thickness_unobserved")
    panel_thickness = np.quantile(depth[strip], .99)
    half_width = np.quantile(abs(lateral[strip]), .995)
    if not .003 < panel_thickness < .025 or not .025 < half_width < .125:
        raise ValueError("moving_front_geometry_ambiguous")
    # Select the dominant horizontal layer above the front edge. A held or
    # resting object on the roof can contribute high but nonplanar returns.
    roof = ((abs(lateral) < half_width * .55) & (height > top + .003)
            & (height < top + .03) & (depth > .02) & (depth < .26))
    if roof.sum() < 12:
        raise ValueError("cabinet_roof_unobserved")
    bins, counts = np.unique(np.round(height[roof], 3), return_counts=True)
    upper = bins[counts.argmax()]
    roof_slab = roof & (abs(height - upper) < .0008)
    lip = np.quantile(depth[roof_slab], .002)
    return panel_thickness, half_width, top, upper, lip


def closing_geometry(snapshot, cloud, center, out, side, up, front):
    inward = -out
    offset = cloud - center
    depth = (cloud - front) @ inward
    lateral, height = offset @ side, offset @ up
    panel_thickness, half_width, top, upper, lip = panel_and_roof(snapshot, center, out, side, up, front)
    # The sliding front seats against the cabinet lip at its rear surface.
    extension = lip - panel_thickness + .001
    if not .004 < extension < .145:
        raise ValueError("open_drawer_extension_unconfirmed")
    # Carry only the volume belonging to the sliding assembly in the exposed
    # opening. Retain table, roof, side shell, and surrounding clutter.
    panel = (depth > -.006) & (depth < panel_thickness + .006) & (abs(lateral) < half_width + .010)
    tray = (depth >= panel_thickness) & (depth < lip - .004) & (abs(lateral) < half_width + .012)
    moving = (panel | tray) & (height > -.050) & (height < top + .004)
    knob = (depth < -.003) & (np.linalg.norm(offset, axis=1) < .040)
    # Objects on the exposed floor must pass under the housing. Tall contents
    # or an obstruction above the opening are grounds to stop the push.
    cavity = (depth > .020) & (depth < lip - .008) & (abs(lateral) < .075)
    obstruction = cavity & (height > upper - .010) & (height < upper + .085)
    if obstruction.sum() > 3:
        raise DrawerObstruction("object_protrudes_above_drawer_clearance", cloud[obstruction], up,
                                center @ up + upper - .010)
    return float(extension), moving, knob, dict(thickness_m=float(panel_thickness),
             observed_half_width_m=float(half_width), lip_from_face_m=float(lip))


def moving_clear(mp, path, shift, moving_tree, radius):
    # Sample the moving drawer at matching substeps of the robot trajectory.
    # Static geometry is already checked continuously by the native IK tracker.
    fractions = np.linspace(.0, 1., 5, endpoint=False)
    samples = (path[:-1, None] + fractions[None, :, None] * np.diff(path, axis=0)[:, None]).reshape(-1, path.shape[1])
    samples = np.vstack((samples, path[-1]))
    balls = mp.fk(samples)
    rel = balls[:, :, :3] - np.linspace(0., 1., len(samples))[:, None, None] * shift
    distance, _ = moving_tree.query(rel)
    return bool(np.all(distance >= balls[:, :, 3] + radius))


def close_knob_drawer(controller, request):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_hand_required")
    snapshot = controller.capture_views()
    robot = controller.robot
    mp = robot.motion_planning
    env = controller.environment(snapshot)
    cloud = env.pointcloud
    try:
        center, out, side, up, front = drawer_geometry(snapshot, cloud, request)
        extension, moving, knob, panel_fit = closing_geometry(snapshot, cloud, center, out, side, up, front)
    except ValueError as error:
        result = dict(status="not_executed", reason=str(error))
        if isinstance(error, DrawerObstruction):
            result["drawer_obstruction"] = error.location(snapshot)
        return result
    if moving.sum() < 8 or not knob.any():
        return dict(status="not_executed", reason="moving_front_unobserved")
    controller.log.record("closing_geometry", dict(source=snapshot.observation_id, center=center.tolist(),
                          outward=out.tolist(), measured_extension_m=extension,
                          moving_points=int(moving.sum()), knob_points=int(knob.sum()), panel_fit=panel_fit))
    q = planning_snapshot(robot, snapshot, "close").configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, q, context=env.context):
        return dict(status="not_executed", reason="no_initial_finger_connection")
    fingers = finger_dict(robot, q)
    static = cloud[~(moving | knob)]
    shift = -(extension + .0025) * out
    contact = mp.prepare_context(pointcloud=cloud[~knob], point_radius=env.point_radius)
    stroke_context = mp.prepare_context(pointcloud=static, point_radius=env.point_radius)
    after = mp.prepare_context(pointcloud=np.vstack((static, cloud[moving] + shift)), point_radius=env.point_radius)
    tree = cKDTree(cloud[moving])
    contacts = []
    for angle in (0, 15, 30, 45):
        theta = np.deg2rad(angle)
        approach = -out * np.cos(theta) - up * np.sin(theta)
        for flip in (-1, 1):
            axis = side * flip
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack((np.cross(axis, approach), axis, approach))
            # Closed fingertip reaches past TCP. Its end presses the knob cap;
            # the TCP itself remains outside the moving face.
            pose[:3, 3] = center + .009 * out - .007 * approach
            contacts.append(pose)
    spacing = controller.motion_settings["track_spacing_m"]
    controller.set_phase("drawer_press_planning")
    ik = mp.ik(np.asarray(contacts), gripper=fingers, reference_joints=q, num_retries=18,
               context=contact)
    failures = {}
    def reject(phase):
        failures[phase] = failures.get(phase, 0) + 1
    for i in np.argsort(np.linalg.norm(ik.valid_solutions - q, axis=1)):
        start = ik.valid_solutions[i]
        pose = contacts[ik.valid_indices[i, 0]]
        pre = mp.ik_track(poses(pose, .065 * out + .015 * up, spacing)[None], start,
                          num_retries=1, context=contact)
        if not len(pre.valid_indices):
            reject("approach")
            continue
        approach = pre.valid_trajectories[0][::-1]
        targets = poses(pose, shift, spacing)
        push = mp.ik_track(targets[None], start, num_retries=1, context=stroke_context)
        if not len(push.valid_indices):
            if "press" not in failures and push.failed_configurations is not None:
                failed = push.failed_configurations[0, 0]
                if np.isfinite(failed).all():
                    balls = mp.fk(failed[None])[0]
                    dst, idx = cKDTree(static).query(balls[:, :3])
                    gap = dst - balls[:, 3] - env.point_radius
                    k = np.argsort(gap)[:5]
                    controller.log.record("press_rejection", dict(
                        track_reason=str(push.failure_reasons.flat[0]),
                        completed_waypoints=int(push.completed_steps.flat[0]),
                        nearest_static=static[idx[k]].tolist(), minimum_margins=gap[k].tolist(),
                        spheres=balls[k].tolist(), self_valid=bool(mp.validate(failed)),
                        front=front.tolist(), pose=pose.tolist()))
            reject("press")
            continue
        path = push.valid_trajectories[0]
        if not moving_clear(mp, path, shift, tree, env.point_radius):
            reject("moving_panel")
            continue
        end = targets[-1]
        retreat = mp.ik_track(poses(end, .080 * out + .025 * up, spacing)[None], path[-1],
                              num_retries=1, context=after)
        if not len(retreat.valid_indices):
            reject("withdraw")
            continue
        transit = mp.plan_trajectory(q, approach[:1], context=env.context, lock_joints=tuple(fingers),
                                     time_limit=1.2, config_path=controller.config_path)
        if not len(transit.trajectories):
            reject("transit")
            continue
        withdrawn = retreat.valid_trajectories[0]
        segments = [("close_empty_hand", q[None], 0., 15), ("transit", transit.trajectories[0], 0., 0),
                    ("touch_knob", approach, 0., 4), ("press_shut", path, 0., 12),
                    ("withdraw", withdrawn, 0., 0), ("open_empty_hand", [], 1., 12)]
        # Validate hand opening only after it is clear of the seated knob.
        final = withdrawn[-1].copy()
        opened = planning_snapshot(robot, snapshot, "open").configuration.configuration
        for name in fingers:
            index = robot.joint_names.index(name)
            final[index] = opened[index]
        if not mp.validate_observed_motion(withdrawn[-1], final, context=after):
            reject("hand_opening")
            continue
        commands, phases = compile_segments(controller, segments, speed_scale=.65)
        return controller.execute_trajectory(commands, phases, final_joints=final, final_eef=mp.eefk(final[None])[0])
    return dict(status="not_executed", reason="no_connected_drawer_press", rejected=failures)
