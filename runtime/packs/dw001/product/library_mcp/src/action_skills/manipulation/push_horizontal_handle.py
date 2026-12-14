"""Push the outer face of an extended rail handle toward its observed closed alignment."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from roboeden_action_tools.geometry import PlanningGeometry
from ..contracts import BoxHint
from ._motion import compile_segments, planning_snapshot
from .place_in_open_container import _boxed_depth


def _push_geometry(controller, request):
    snapshot = controller.capture_views()
    env = controller.environment(snapshot)
    hint = request.handle_hint
    raw = _boxed_depth(snapshot, hint)
    lo, hi = np.array(hint.bbox_xyxy).reshape(2, 2)
    center = (lo + hi) / 2
    half = .055 * (hi - lo)
    middle = _boxed_depth(snapshot, BoxHint(camera_id=hint.camera_id,
        bbox_xyxy=tuple(np.r_[center-half, center+half])))
    up = snapshot.T_world_root[2, :3]
    if len(middle) < 6:
        raise ValueError("missing_handle_center_depth")
    z_mid = np.median(middle @ up)
    bar = raw[abs(raw @ up - z_mid) < .019]
    if len(bar) < 12:
        raise ValueError("insufficient_handle_depth")
    horizontal = bar - np.outer(bar @ up, up)
    _, values, axes = np.linalg.svd(horizontal - np.median(horizontal, axis=0), full_matrices=False)
    if values[0] < 1.5 * values[1]:
        raise ValueError("ambiguous_handle_axis")
    outward = np.cross(up, axes[0])
    if outward @ np.mean(bar, axis=0) > 0:
        outward *= -1
    # An oblique box can include a parallel rim. Fit the axis to the outer bar only.
    bar = bar[bar @ outward >= np.quantile(bar @ outward, .95) - .021]
    flat = bar - np.outer(bar @ up, up)
    tangent = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)[2][0]
    refined = np.cross(up, tangent)
    outward = refined if refined @ outward > 0 else -refined
    front = _boxed_depth(snapshot, request.moving_front_hint)
    fixed = _boxed_depth(snapshot, request.fixed_front_hint)
    if min(len(front), len(fixed)) < 8:
        raise ValueError("missing_front_reference")
    travel = np.median(front @ outward) - np.median(fixed @ outward)
    if not .012 < travel < .40:
        raise ValueError("no_measured_open_stroke")
    cloud = env.pointcloud
    height, lateral, depth = cloud @ up, cloud @ tangent, cloud @ outward
    face = np.quantile(bar @ outward, .95)
    side = np.median(bar @ tangent)
    # Use the fused side-face samples to set the center below the top edge.
    face_rows = (abs(depth-face) < .008) & (abs(lateral-side) < .035)
    face_rows &= abs(height - z_mid) < .025
    if not np.any(face_rows):
        raise ValueError("missing_handle_face_depth")
    z = np.median(np.quantile(height[face_rows], [.05,.95]))
    # Retain the stationary frame and tabletop. Only translate raised, connected
    # geometry leading from the handle into the exposed part of the tray.
    zone = (abs(lateral - side) < np.ptp(bar @ tangent) * .65 + .014)
    zone &= (depth > np.median(fixed @ outward) + .008) & (depth < face + .012)
    zone &= (height > min(z - .035, np.median(front @ up) - .033)) & (height < np.median(fixed @ up) - .010)
    rows = np.flatnonzero(zone)
    if not len(rows):
        raise ValueError("handle_motion_geometry_missing")
    tree = cKDTree(cloud[rows])
    graph = tree.sparse_distance_matrix(tree, .014, output_type="coo_matrix")
    _, labels = connected_components(graph)
    distance, nearest = tree.query(np.vstack([bar, front]))
    connected = np.unique(labels[nearest[distance < .008]])
    moving = np.zeros(len(cloud), dtype=bool)
    moving[rows] = np.isin(labels, connected)
    if not np.any(moving):
        raise ValueError("handle_motion_geometry_missing")
    contact = moving & (depth >= face - .024) & (abs(lateral-side) < .032) & (abs(height-z) < .018)
    center = face * outward + side * tangent + z * up
    controller.log.record("push_geometry", dict(outward=outward.tolist(), travel_m=float(travel),
        contact_center=center.tolist(), fixed_depth=float(np.median(fixed @ outward)),
        moving_depth=float(np.median(front @ outward)), moving_rows=int(moving.sum()), moving_depth_range=(np.quantile(depth[moving],[0.,1.])-face).tolist(),
        contact_rows=int(contact.sum())))
    return snapshot, env, up, tangent, outward, travel, center, moving, contact


def push_horizontal_handle(controller, request):
    if controller.memory.state.get("held"):
        return dict(status="not_executed", reason="empty_gripper_required")
    controller.set_phase("push_perception")
    snapshot, env, up, tangent, outward, travel, center, moving, contact = _push_geometry(controller, request)
    robot = controller.robot
    motion = robot.motion_planning
    closed = planning_snapshot(robot, snapshot, "close").configuration.configuration
    if not motion.validate_observed_motion(snapshot.joints, closed, context=env.context):
        return dict(status="not_executed", reason="no_gripper_closing_connection")
    params = robot.get_parameters()
    fingers = params.get("planning_gripper_joint_names", params["gripper_joint_names"])
    fixed_fingers = {k: closed[robot.joint_names.index(k)] for k in fingers}
    measured_grip = robot.gripper_root_poses(closed[None], T_world_root=snapshot.T_world_root)[0]
    grip_to_eef = np.linalg.inv(measured_grip) @ snapshot.T_world_root @ snapshot.T_root_eef
    tip = params["gripper"]["sweep"]["fingertip_depth"]
    static = env.pointcloud[~moving]
    body = env.pointcloud[moving & ~contact]
    def context(offset):
        points = np.vstack((static, body - outward * offset))
        return PlanningGeometry(robot, snapshot, points, [], point_radius=env.point_radius).context
    # Each section retains surrounding obstacles and the predicted drawer at
    # that section's start and end. Only the fingertip contact patch is allowed.
    offsets = np.linspace(0., travel, max(2, int(np.ceil(travel/.018)) + 1))
    contexts = [context(s) for s in offsets]
    poses = []
    for pitch in np.deg2rad([50, 65, 75, 35, 85, 20, 5]):
        approach = -outward * np.cos(pitch) - up * np.sin(pitch)
        for roll in np.deg2rad(np.arange(0,360,30)):
            grip = np.eye(4)
            across = np.cos(roll)*tangent + np.sin(roll)*np.cross(approach,tangent)
            grip[:3,:3] = np.column_stack((across, np.cross(approach,across), approach))
            grip[:3,3] = center - approach * tip
            poses.append(grip @ grip_to_eef)
    controller.set_phase("push_planning")
    ik = motion.ik(np.array(poses), gripper=fixed_fingers, reference_joints=closed,
                   num_retries=24, num_solutions=None, context=contexts[0])
    # Score each distinct contact orientation by joint distance and evaluate the
    # short linear tracks in parallel, retaining their exact source indices.
    values = ik.valid_solutions
    costs = np.linalg.norm(values - closed, axis=1)
    groups = ik.valid_indices[:, 0]
    ordered = sorted(np.unique(groups), key=lambda g: costs[groups == g].min())
    selected = [i for g in ordered for i in np.flatnonzero(groups == g)[np.argsort(costs[groups == g])[:3]]]
    start = values[selected]
    diagnostics = dict(contact_ik=len(values), branches=len(start))

    def tracks(joints, direction, distance, ctx):
        pose = motion.eefk(joints)
        steps = max(1, int(np.ceil(distance / .012)))
        targets = np.repeat(pose[:, None], steps, axis=1)
        targets[:, :, :3, 3] += direction * np.linspace(distance/steps, distance, steps)[None, :, None]
        result = motion.ik_track(targets, joints, num_retries=2, context=ctx,
                                 max_joint_step=.35)
        # One valid warm-started branch per input track.
        ids, first = np.unique(result.valid_indices[:, 0], return_index=True)
        return ids, result.valid_trajectories[first]

    away = (outward + 1.5 * up) / np.sqrt(3.25)
    if not len(start):
        return dict(status="not_executed", reason="no_contact_ik")
    ids, backward = tracks(start, away, .065, contexts[0])
    diagnostics["approaches"] = len(ids)
    paths = start[ids, None, :]
    approaches = backward[:, ::-1, :]
    progress = []
    for i, delta in enumerate(np.diff(offsets)):
        if not len(paths):
            break
        ids, segment = tracks(paths[:, -1], -outward, delta, contexts[i])
        n, k, d = segment.shape
        if n:
            valid = motion.validate_motions(segment[:, :-1].reshape(-1,d),
                                            segment[:, 1:].reshape(-1,d),
                                            context=contexts[i+1]).reshape(n,k-1).all(axis=1)
            ids, segment = ids[valid], segment[valid]
        approaches = approaches[ids]
        paths = np.concatenate([paths[ids], segment[:, 1:]], axis=1)
        progress.append(len(paths))
    diagnostics["stroke_branches"] = progress
    if len(paths):
        ids, retreats = tracks(paths[:, -1], away, .075, contexts[-1])
        diagnostics["withdrawals"] = len(ids)
        for index, withdrawal in zip(ids, retreats):
            approach = approaches[index]
            transit = motion.plan_trajectory(closed, approach[:1], context=env.context,
                lock_joints=fingers, time_limit=1., config_path=controller.config_path)
            if not len(transit.trajectories):
                continue
            opened = withdrawal[-1].copy()
            for name in fingers:
                opened[robot.joint_names.index(name)] = params["gripper"]["open"][name]
            if not motion.validate_observed_motion(withdrawal[-1], opened, context=contexts[-1]):
                continue
            commands, phases = compile_segments(controller, [
                ("close", closed[None], 0., 20), ("transit", transit.trajectories[0], 0., 0),
                ("approach", approach, 0., 0), ("push", paths[index], 0., 15),
                ("withdraw", withdrawal, 0., 0), ("release", opened[None], 1., 20)])
            controller.log.record("planning", diagnostics)
            return controller.execute_trajectory(commands, phases, gripper_phase="release",
                final_joints=opened, final_eef=motion.eefk(opened[None])[0])
    controller.log.record("planning", diagnostics)
    return dict(status="not_executed", reason="no_connected_handle_push", diagnostics=diagnostics)
