"""Grasp a protruding knob and pull perpendicular to the observed front panel."""

import numpy as np
from roboeden_action_tools.box_perception import box_points
from roboeden_action_tools.geometry import PlanningGeometry
from roboeden_action_tools.motion import translation_tracks
from ._motion import compile_segments, planning_snapshot


def handle_frame(patch, candidates, up):
    """Use the panel's local plane to separate a knob from the surface behind it."""
    if len(patch) < 8 or len(candidates) < 8:
        raise ValueError("insufficient_panel_or_handle_depth")
    origin = np.median(patch, axis=0)
    _, _, basis = np.linalg.svd(patch - origin, full_matrices=False)
    normal = basis[-1]
    if abs(normal @ up) > .3 or np.quantile(abs((patch - origin) @ normal), .75) > .003:
        raise ValueError("panel_face_not_vertical_or_planar")
    normal = normal - (normal @ up) * up
    normal /= np.linalg.norm(normal)
    depth = (candidates - origin) @ normal
    if abs(np.quantile(depth, .1)) > abs(np.quantile(depth, .9)):
        normal = -normal
        depth = -depth
    knob = candidates[depth > .006]
    if len(knob) < 6:
        raise ValueError("no_distinct_protruding_handle")
    side = np.cross(up, normal)
    axes = np.stack([normal, side, up])
    lo, hi = np.quantile(knob @ axes.T, [.05, .95], axis=0)
    center = ((lo + hi) * .5) @ axes
    return center, normal, side, origin, knob


def grasp_poses(center, normal, side, up, fingertip_depth):
    """Keep fingertips on the protrusion and wrist outside the drawer."""
    poses = []
    for tilt in (0, 20, 40, 60, 78):
        angle = np.deg2rad(tilt)
        approach = -np.cos(angle) * normal - np.sin(angle) * up
        for roll in (0, 180, 90, -90, 45, -45):
            theta = np.deg2rad(roll)
            close = np.cos(theta) * side + np.sin(theta) * np.cross(approach, side)
            for inset in (.006, .010):
                pose = np.eye(4)
                pose[:3, :3] = np.column_stack([close, np.cross(approach, close), approach])
                pose[:3, 3] = center - (fingertip_depth - inset) * approach
                poses.append(pose)
    return np.array(poses)


def open_drawer_by_handle(controller, request):
    if (controller.memory.state or {}).get("held"):
        return dict(status="not_executed", reason="gripper_occupied")
    robot = controller.robot
    mp = robot.motion_planning
    controller.set_phase("target_perception")
    snapshot = controller.capture_views()
    environment = controller.environment(snapshot)
    cloud = environment.pointcloud
    panel = request.panel_hint
    patch_rows, _ = box_points(snapshot, cloud, {panel.camera_id: panel.bbox_xyxy})
    knob_rows, _ = box_points(snapshot, cloud, {h.camera_id: h.bbox_xyxy for h in request.target_hints})
    up = snapshot.T_world_root[2, :3]
    try:
        center, normal, side, origin, knob = handle_frame(cloud[patch_rows], cloud[knob_rows], up)
    except ValueError as exc:
        return dict(status="not_executed", reason=str(exc), panel_points=len(patch_rows),
                    boxed_points=len(knob_rows))
    controller.log.record("handle_geometry", dict(center_root=center.tolist(), normal_root=normal.tolist(),
                           panel_points=len(patch_rows), knob_points=len(knob)))
    controller.set_phase("drawer_planning")
    profile = robot.get_parameters()
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    opened = planning_snapshot(robot, snapshot, "open").configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, opened, context=environment.context):
        return dict(status="not_executed", reason="no_opening_connection")
    gripper = robot.gripper_root_poses(snapshot.configuration.configuration[None],
                                       T_world_root=snapshot.T_world_root)[0]
    gripper_to_eef = np.linalg.inv(gripper) @ snapshot.T_world_root @ snapshot.T_root_eef
    sweep = profile["gripper"]["sweep"]
    tip = sweep["offset_open"][2] + .5 * sweep["extents_open"][2]
    grasps = grasp_poses(center, normal, side, up, tip)
    contacts = grasps @ gripper_to_eef
    grip = {name: opened[robot.joint_names.index(name)] for name in fingers}
    direct = mp.ik(contacts, gripper=grip, reference_joints=opened,
                   context=environment.context, num_retries=12, num_solutions=None)
    ids, starts = direct.valid_indices[:, 0], direct.valid_solutions
    controller.log.record("handle_ik", dict(candidates=len(contacts), solutions=len(starts)))
    if not len(starts):
        return dict(status="not_executed", reason="no_handle_contact_ik")
    # Keep the nearest solution on each surviving orientation before trying other branches.
    order = np.argsort(np.linalg.norm(starts - opened, axis=1))
    _, first = np.unique(ids[order], return_index=True)
    order = np.r_[order[np.sort(first)], np.delete(order, np.sort(first))]
    spacing = controller.motion_settings["track_spacing_m"]
    distance = request.pull_distance_m
    # Translate the observed front-face neighborhood and knob for release clearance.
    # Retain all other observed obstacles, including the stationary cabinet.
    rel = cloud - origin
    knob_centered = cloud - center
    moving = ((abs(rel @ normal) < .004) | ((rel @ normal > .004) &
              (np.linalg.norm(knob_centered, axis=1) < .035))) & (
              abs(knob_centered @ side) < .13) & (abs(knob_centered @ up) < .06)
    shifted = cloud.copy()
    shifted[moving] += normal * distance
    opened_context = PlanningGeometry(robot, snapshot, shifted, [], point_radius=environment.point_radius).context
    for index in order:
        start, candidate = starts[index], ids[index]
        axis = grasps[candidate, :3, 2]
        pose = mp.eefk(start[None])[0]
        reverse = _track(mp, pose, start, -axis, .065, spacing, environment.context)
        if reverse is None:
            continue
        pull = _track(mp, pose, start, normal, distance, spacing, environment.context)
        if pull is None:
            continue
        retreat = _track(mp, mp.eefk(pull[-1:])[0], pull[-1], normal, .048, spacing, opened_context)
        if retreat is None:
            continue
        transit = mp.plan_trajectory(opened, reverse[-1:], context=environment.context,
                                     time_limit=1.0, lock_joints=fingers)
        if not len(transit.trajectories):
            continue
        controller.log.record("drawer_plan", dict(candidate=int(candidate), pull_m=distance,
                               pull_direction_root=normal.tolist(), source_observation_id=snapshot.observation_id))
        commands, phases = compile_segments(controller, [
            ("open", opened[None], 1.0, 12),
            ("transit", transit.trajectories[0], 1.0, 0),
            ("approach", reverse[::-1], 1.0, 0),
            ("close", [], 0.0, 30),
            ("pull", pull, 0.0, 5),
            ("release", [], 1.0, 20),
            ("retreat", retreat, 1.0, 0),
        ])
        return controller.execute_trajectory(commands, phases, gripper_phase="release",
                    final_joints=retreat[-1], final_eef=mp.eefk(retreat[-1:])[0])
    return dict(status="not_executed", reason="no_connected_drawer_path")


def _track(mp, pose, start, direction, distance, spacing, context):
    targets = translation_tracks(pose, direction[None], distance, max(1, int(np.ceil(distance / spacing))))
    result = mp.ik_track(targets, start, context=context, num_retries=1)
    if len(result.valid_indices):
        return result.valid_trajectories[0]
    return None
