"""Wrist-camera motion toward a localized target."""

import numpy as np

from roboeden_pointcloud._camera_views import (
    angle_samples as angle_samples,
    camera_rotation as camera_rotation,
    view_candidates as _view_candidates,
    view_rotations as view_rotations,
    viewing_range,
)
from roboeden_pointcloud._visibility import (
    ViewScreen,
    depth_interval,
    evaluate_view as evaluate_view,
)

from .diagnostics import save_arrays
from .geometry import without


def plan_view(
    robot,
    snapshot,
    points,
    environment,
    *,
    timing,
    depth_margin_m,
    distance_range_m=None,
    angle_constraints=None,
    pose_sampling=None,
    directory=None,
):
    """Plan a constrained wrist-camera view before execution; constraints use robot root axes."""
    camera_names = [
        name
        for name, camera in robot.get_parameters()["cameras"].items()
        if camera["parent_link"] != "world"
    ]
    if len(camera_names) != 1:
        return None, dict(reason="ambiguous_or_missing_wrist_camera")
    camera_name = camera_names[0]
    camera = robot.get_parameters()["cameras"].get(camera_name)
    if camera is None:
        return None, dict(reason="no_wrist_camera")
    interval = depth_interval(camera, depth_margin_m)
    distance_range, warnings = viewing_range(camera, depth_margin_m, distance_range_m)
    if interval is None:
        return None, dict(reason="no_usable_depth_interval")
    q = snapshot.configuration.configuration
    mp = robot.motion_planning
    world_pose = robot.camera_poses(q[None], T_world_root=snapshot.T_world_root)[camera_name][0]
    root_pose = np.linalg.inv(snapshot.T_world_root) @ world_pose
    eef_camera = np.linalg.inv(snapshot.T_root_eef) @ root_pose
    obstacles = without(environment.pointcloud, points)
    screen = ViewScreen(points, obstacles, camera, depth_margin_m)
    current_reason, current_coverage = next(screen.evaluate([root_pose]))
    usable = current_reason == "eligible"
    center = np.median(points, axis=0)
    angle_constraints = angle_constraints or {}
    poses, distances, camera_poses, angles, coverage, rejected = _view_candidates(
        root_pose,
        center,
        eef_camera,
        screen,
        distance_range=distance_range,
        angle_constraints=angle_constraints,
        pose_sampling=pose_sampling,
    )
    diagnostics = dict(
        reason="no_view_path",
        current_view_usable=usable,
        current_target_coverage=current_coverage,
        target_center_root=center.tolist(),
        requested_distance_range_m=distance_range_m,
        effective_distance_range_m=list(distance_range),
        angle_constraints=angle_constraints,
        warnings=warnings,
        candidate_count=len(poses),
        rejected=rejected,
        depth_margin_m=depth_margin_m,
        usable_depth_interval_m=list(interval),
    )
    if directory is not None:
        save_arrays(
            directory / "view_candidates.npz",
            target=points,
            environment=obstacles,
            center=center,
            camera_poses=np.asarray(camera_poses),
            initial_camera=root_pose,
            angles_deg=np.asarray(angles),
            target_coverage=coverage,
        )
    if not poses:
        return None, diagnostics
    fingers = robot.get_parameters().get(
        "planning_gripper_joint_names", robot.get_parameters()["gripper_joint_names"]
    )
    ids = [robot.joint_names.index(n) for n in fingers]
    ik = timing.call(
        "view_ik",
        mp.ik,
        np.array(poses),
        reference_joints=q,
        gripper=dict(zip(fingers, q[ids])),
        context=environment.context,
        num_retries=4,
        num_solutions=None,
        batch_size=len(poses),
    )
    if not len(ik.valid_solutions):
        return None, diagnostics
    # Prefer observable target area; joint distance breaks ties. Failed batches
    # do not discard the remaining reachable camera poses.
    pose_indices = ik.valid_indices[:, 0].astype(int)
    order = np.lexsort((np.linalg.norm(ik.valid_solutions - q, axis=1), -coverage[pose_indices]))
    diagnostics["planned_goals"] = 0
    selected_path = None
    for offset in range(0, len(order), 4):
        rank = order[offset : offset + 4]
        plans = timing.call(
            "view_transit",
            mp.plan_trajectory,
            q,
            ik.valid_solutions[rank],
            context=environment.context,
            lock_joints=fingers,
            time_limit=1.0,
            batch_size=len(rank),
        )
        diagnostics["planned_goals"] += len(rank)
        if not len(plans.trajectories):
            continue
        planned_indices = pose_indices[rank[np.asarray(plans.goal_indices, dtype=int)]]
        costs = [np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in plans.trajectories]
        selected = int(np.lexsort((costs, -coverage[planned_indices]))[0])
        pose_index = int(planned_indices[selected])
        selected_path = plans.trajectories[selected]
        break
    if selected_path is None:
        return None, diagnostics
    final_camera = (
        np.linalg.inv(snapshot.T_world_root)
        @ robot.camera_poses(selected_path[-1:], T_world_root=snapshot.T_world_root)[camera_name][0]
    )
    diagnostics.update(
        reason="view_path_planned",
        target_distance_m=distances[pose_index],
        selected_target_coverage=float(coverage[pose_index]),
        selected_angles_deg=dict(zip(("azimuth", "elevation", "roll"), angles[pose_index])),
        planned_camera_root=final_camera.tolist(),
    )
    if directory is not None:
        save_arrays(
            directory / "view_plan.npz",
            joint_path=selected_path,
            camera=final_camera,
            requested_camera=camera_poses[pose_index],
            center=center,
        )
    return dict(path=selected_path, camera_id=camera_name), diagnostics
