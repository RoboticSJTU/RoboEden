"""Pinch a projecting upright stem and pull perpendicular to its observed drawer front."""

import numpy as np

from roboeden_action_tools.box_perception import box_points
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.motion import translation_tracks
from roboeden_action_tools.perception import mask_world_points

from ._motion import compile_segments, planning_snapshot


def _locate(snapshot, environment, request):
    cloud = environment.pointcloud

    def raw_points(hint):
        frame = snapshot.images[hint.camera_id]
        h, w = frame.depth.shape
        x0, y0, x1, y1 = np.asarray(hint.bbox_xyxy) * [w, h, w, h]
        mask = np.zeros((h, w), dtype=bool)
        mask[int(np.ceil(y0)):int(np.ceil(y1)), int(np.ceil(x0)):int(np.ceil(x1))] = True
        _, world = mask_world_points(frame, mask)
        return (world - snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]

    panel, handle = raw_points(request.front_hint), raw_points(request.handle_hint)
    if min(len(panel), len(handle)) < 8:
        raise ValueError("insufficient_panel_or_handle_depth")
    up = snapshot.T_world_root[2, :3]
    # Fit vertical planes by scoring horizontal normals over a half turn.
    x = np.eye(3)[np.argmin(np.abs(up))]
    x -= (x @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    angles = np.deg2rad(np.arange(180))
    normals = np.cos(angles[:, None]) * x + np.sin(angles[:, None]) * y
    depth = panel @ normals.T
    offsets = np.median(depth, axis=0)
    residual = abs(depth - offsets)
    best = np.argmin(np.median(residual, axis=0))
    normal = normals[best]
    inliers = residual[:, best] <= .006
    if np.mean(inliers) < .65 or np.ptp(panel[inliers] @ np.cross(up, normal)) < .018:
        raise ValueError("drawer_front_normal_ambiguous")
    offset = offsets[best]
    # The protruding handle resolves the otherwise ambiguous plane orientation.
    extremes = np.quantile(handle @ normal - offset, [.1, .9])
    if abs(extremes[0]) > abs(extremes[1]):
        normal, offset = -normal, -offset
    separation = handle @ normal - offset
    front = np.quantile(separation, .90)
    stem = handle[(separation >= max(.014, front - .021)) & (separation <= front + .007)]
    if len(stem) < 6:
        raise ValueError("no_protruding_handle_depth")
    low, high = np.quantile(stem @ up, [.04, .96])
    if high - low < .012:
        raise ValueError("upright_handle_height_ambiguous")
    middle = stem[(stem @ up >= low) & (stem @ up <= high)]
    hint = request.handle_hint
    rows, _ = box_points(snapshot, cloud, {hint.camera_id: hint.bbox_xyxy})
    contact_cloud = cloud[rows]
    gap = contact_cloud @ normal - offset
    contact_cloud = contact_cloud[(gap >= max(.014, front - .026)) & (gap <= front + .012)]
    return normal, up, contact_cloud, np.median(middle, axis=0), np.ptp(stem @ np.cross(normal, up))



def _track(mp, start, pose, direction, distance, spacing, context, diagnostics):
    steps = max(1, int(np.ceil(distance / spacing)))
    targets = translation_tracks(pose, direction[None], distance, steps)
    result = mp.ik_track(targets, start[None], num_retries=2, context=context,
                         max_joint_step=.35)
    if not len(result.valid_indices):
        diagnostics.append(dict(reason=result.failure_reasons.ravel().tolist(),
                                completed=result.completed_steps.ravel().tolist()))
        return None
    return result.valid_trajectories[0]


def pull_sliding_handle(controller, request):
    return _slide_handle(controller, request, closing=False)


def push_sliding_handle(controller, request):
    return _slide_handle(controller, request, closing=True)


def _slide_handle(controller, request, *, closing):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_gripper_required")
    controller.set_phase("drawer_perception")
    robot = controller.robot
    observed = controller.capture_views()
    base = controller.environment(observed)
    outward, up, stem, center, width = _locate(observed, base, request)
    sideways = np.cross(outward, up)
    if not len(stem):
        return dict(status="not_executed", reason="handle_absent_from_collision_cloud")
    profile = robot.get_parameters()
    sweep = profile["gripper"]["sweep"]
    travel = sweep["extents_open"][0]
    if width <= .004 or width >= travel - .004:
        return dict(status="not_executed", reason="handle_width_outside_gripper_range")
    controller.log.record("perception", dict(stem_points=len(stem), center=center.tolist(),
        outward=outward.tolist(), visible_width_m=float(width), travel_m=request.travel_m))

    controller.set_phase("drawer_planning")
    motion = robot.motion_planning
    opened = planning_snapshot(robot, observed, "close" if closing else "open").configuration.configuration
    if closing and not motion.validate_observed_motion(observed.joints, opened, context=base.context):
        return dict(status="not_executed", reason="no_empty_gripper_closing_connection")
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    finger_ids = [robot.joint_names.index(name) for name in fingers]
    open_fingers = {name: float(opened[i]) for name, i in zip(fingers, finger_ids)}
    gripper_world = robot.gripper_root_poses(opened[None], T_world_root=observed.T_world_root)[0]
    gripper_to_eef = np.linalg.inv(gripper_world) @ observed.T_world_root @ observed.T_root_eef
    spacing = controller.motion_settings["track_spacing_m"]
    direction = -outward if closing else outward
    moving = stem
    if closing:
        # The depth bounds of the selected front and the stroke distinguish the
        # moving drawer from the fixed housing. Keep tabletop and cabinet rows.
        hint = request.drawer_hint
        rows, _ = box_points(observed, base.pointcloud, {hint.camera_id: hint.bbox_xyxy})
        boxed = base.pointcloud[rows]
        # A wrist view may see the reverse surface of the moving stem that
        # the external hint cannot see. Associate all views in the same
        # drawer-local prism; use the boxed front to bound it laterally.
        handle_depth = stem @ outward
        front_rows, _ = box_points(observed, base.pointcloud,
            {request.front_hint.camera_id: request.front_hint.bbox_xyxy})
        face_depth = np.median(base.pointcloud[front_rows] @ outward)
        panel = boxed[np.abs(boxed @ outward - face_depth) < .012]
        if len(panel) < 8:
            return dict(status="not_executed", reason="drawer_front_extent_unclear")
        cloud = base.pointcloud
        depth = cloud @ outward
        lateral = cloud @ sideways
        height = cloud @ up
        # A plane slice across the front can also include the tabletop at its
        # bottom. The exposed drawer moves above that support. The raised
        # connecting bracket can extend one depth voxel beyond the panel.
        low_height = np.quantile(panel @ up, .025) + .006
        high_height = max(np.max(panel @ up), np.max(stem @ up)) + .012
        band = ((depth <= np.max(handle_depth) + .006)
                & (depth >= face_depth - request.travel_m - .008)
                & (lateral >= (panel @ sideways).min() - .008)
                & (lateral <= (panel @ sideways).max() + .008)
                & (height >= low_height) & (height <= high_height))
        moving = np.vstack((stem, cloud[band]))
        controller.log.record("moving_drawer", dict(panel_points=len(panel), moving_points=int(band.sum()),
            panel_extent_m=np.ptp(panel,axis=0).tolist(), handle_depth=handle_depth.max(),
            face_depth=face_depth))
    static = without(base.pointcloud, moving)
    hold_context = PlanningGeometry(robot, observed, static, moving, point_radius=base.point_radius).context
    release_scene = np.vstack([static, moving + request.travel_m * direction])
    release_context = PlanningGeometry(robot, observed, release_scene, [], point_radius=base.point_radius).context
    rejects = dict(contact=0, approach=0, pull=0, retreat=0, transit=0)
    failures = {stage: [] for stage in ("approach", "pull", "retreat")}
    candidates = []
    pitch_samples = [55., 70., 30., 12., 0., -15.] if closing else [30., 50., 12., 65., 0., -15.]
    for pitch in np.deg2rad(pitch_samples):
        approach = -np.cos(pitch) * outward - np.sin(pitch) * up
        for sign in (1, -1):
            jaw_axis = sign * sideways
            for height in (0., -.010, .010):
                grip = np.eye(4)
                grip[:3, :3] = np.column_stack((jaw_axis, np.cross(approach, jaw_axis), approach))
                if closing:
                    # Brace the distal fingertips against the outward face.
                    # This leaves the palm and wrist outside the drawer's path.
                    front_offset = np.quantile(stem @ outward, .96) - center @ outward
                    touch = center + (front_offset + .006) * outward + height * up
                    grip[:3, 3] = touch - approach * sweep["fingertip_depth"]
                else:
                    grip[:3, 3] = center + height * up - grip[:3, :3] @ sweep["offset_open"]
                candidates.append((grip @ gripper_to_eef, approach))
    poses = np.array([pose for pose, _ in candidates])
    ik = motion.ik(poses, gripper=open_fingers, reference_joints=opened,
                   num_retries=12, num_solutions=None, context=base.context)
    indices = ik.valid_indices[:, 0]
    for index, (pose, approach) in enumerate(candidates):
        branches = ik.valid_solutions[indices == index]
        if not len(branches):
            rejects["contact"] += 1
            continue
        ordered = np.argsort(np.linalg.norm(branches - opened, axis=1))
        for contact in branches[ordered[:3]]:
            reverse = _track(motion, contact, motion.eefk(contact[None])[0], -approach, .068, spacing, base.context, failures["approach"])
            if reverse is None:
                rejects["approach"] += 1
                continue
            held = contact.copy()
            for i, name in zip(finger_ids, fingers):
                closed = profile["gripper"]["close"][name]
                held[i] = closed + (width / travel) * (opened[i] - closed)
            pull = _track(motion, held, pose, direction, request.travel_m, spacing, hold_context, failures["pull"])
            if pull is None:
                if closing and controller.diagnostic_directory is not None and rejects["pull"] == 0:
                    np.savez_compressed(controller.diagnostic_directory / "push_context.npz",
                        static=static, moving=moving, held=held, center=center, axis=outward,
                        start=pose, direction=direction, point_radius=base.point_radius)
                rejects["pull"] += 1
                continue
            released = pull[-1].copy()
            released[finger_ids] = opened[finger_ids]
            end = motion.eefk(released[None])[0]
            retreat = _track(motion, released, end, -approach, .06, spacing, release_context, failures["retreat"])
            if retreat is None:
                rejects["retreat"] += 1
                continue
            # Once clear of the stem, lift the open fingers above the drawer front.
            # The elbow can then leave the mechanism without sweeping along the table.
            elevated = _track(motion, retreat[-1], motion.eefk(retreat[-1:])[0], up,
                              .08, spacing, release_context, failures["retreat"])
            if elevated is None:
                rejects["retreat"] += 1
                continue
            retreat = np.concatenate((retreat, elevated[1:]))
            transit = motion.plan_trajectory(opened, reverse[-1:], context=base.context,
                                             lock_joints=fingers, time_limit=1.,
                                             config_path=controller.config_path)
            if not len(transit.trajectories):
                rejects["transit"] += 1
                continue
            if closing:
                # Open only after clearing the closed drawer and its contents.
                opened_at_exit = elevated[-1].copy()
                for i, name in zip(finger_ids, fingers):
                    opened_at_exit[i] = profile["gripper"]["open"][name]
                if not motion.validate_observed_motion(elevated[-1], opened_at_exit, context=release_context):
                    continue
                segments = [
                    ("prepare_push", opened[None], 0., 20),
                    ("transit", transit.trajectories[0], 0., 0),
                    ("approach", reverse[::-1], 0., 0),
                    ("push", pull, 0., 12),
                    ("withdraw", retreat, 0., 0),
                    ("release", opened_at_exit[None], 1., 20),
                ]
                final = opened_at_exit
            else:
                segments = [
                ("transit", transit.trajectories[0], 1., 0),
                ("approach", reverse[::-1], 1., 0),
                ("pinch", [], 0., 30),
                ("pull", pull, 0., 8),
                ("release", [], 1., 22),
                ("retreat", retreat, 1., 0),
                ]
                final = retreat[-1]
            commands, phases = compile_segments(controller, segments)
            controller.log.record("planning", dict(rejections=rejects, travel_m=request.travel_m))
            return controller.execute_trajectory(commands, phases, gripper_phase="release",
                final_joints=final, final_eef=motion.eefk(final[None])[0])
    controller.log.record("tracking_failures", failures)
    return dict(status="not_executed", reason="no_connected_handle_pull", rejections=rejects)
