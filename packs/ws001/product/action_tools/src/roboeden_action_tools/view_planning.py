"""Wrist-camera motion toward a localized target."""

import numpy as np
from .diagnostics import save_arrays
from scipy.spatial import cKDTree
from .geometry import without


def depth_interval(camera, margin):
    """Return the preferred optical-depth interval for view poses, not image filtering."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid observation depth margin")
    bounds = camera.get("depth_range_m")
    if bounds is None:
        return None
    near, far = map(float, bounds)
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        return None
    return (near + margin, far - margin) if near + margin < far - margin else None


def evaluate_view(T_root_camera, points, obstacles, camera, *, depth_margin_m):
    """Return eligibility, reason, distance and estimated usable target fraction."""
    distance = float(np.linalg.norm(points - T_root_camera[:3, 3], axis=1).min())
    camera_points = (points - T_root_camera[:3, 3]) @ T_root_camera[:3, :3]
    interval = depth_interval(camera, depth_margin_m)
    if interval is None:
        return False, "no_usable_depth_interval", distance, 0.0
    near, far = interval
    depth_ok = (camera_points[:, 2] >= near) & (camera_points[:, 2] <= far)
    visible = np.flatnonzero(depth_ok)
    if not len(visible):
        return False, "depth_range", distance, 0.0
    uv = camera_points[visible] @ np.asarray(camera["K"]).T
    uv = uv[:, :2] / uv[:, 2, None] / [camera["width"], camera["height"]]
    visible = visible[np.all((uv >= 0) & (uv <= 1), axis=1)]
    if not len(visible):
        return False, "field_of_view", distance, 0.0
    coverage = len(visible) / len(points)
    if len(obstacles):
        target = points[visible[:: max(1, len(visible) // 16)]]
        fractions = np.linspace(0.1, 0.90, 16)
        rays = T_root_camera[:3, 3] + fractions[:, None, None] * (
            target[None] - T_root_camera[:3, 3]
        )
        blocked = (
            cKDTree(obstacles).query(rays.reshape(-1, 3))[0].reshape(len(fractions), -1) < 0.012
        ).any(axis=0)
        if blocked.all():
            return False, "known_occlusion", distance, 0.0
        coverage *= 1.0 - blocked.mean()
    return True, "eligible", distance, float(coverage)


def viewing_range(camera, margin, requested=None):
    """Clamp each requested distance bound to the usable optical-depth interval."""
    interval = depth_interval(camera, margin)
    if interval is None:
        return None, []
    if requested is None:
        return interval, []
    clipped = tuple(float(x) for x in np.clip(requested, *interval))
    warnings = []
    if not np.allclose(clipped, requested, rtol=0, atol=1e-12):
        warnings.append(
            dict(
                code="distance_range_clipped",
                requested_m=list(requested),
                effective_m=list(clipped),
                usable_depth_m=list(interval),
            )
        )
    return clipped, warnings


def angle_samples(bounds, defaults, *, periodic=False, count=3):
    if bounds is None:
        return np.unique(defaults)
    low, high = bounds
    if periodic and low > high:
        high += 360
    samples = np.linspace(low, high, count)
    return np.unique((samples + 180) % 360 - 180 if periodic else samples)


def camera_rotation(azimuth, elevation, roll=0):
    """Root-frame target-to-camera azimuth/elevation; right-hand roll about optical +Z."""
    az, el, roll = np.radians([azimuth, elevation, roll])
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    z = -direction
    x = np.array([-np.sin(az), np.cos(az), 0.0])
    y = np.cross(z, x)
    return np.column_stack(
        (np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y, z)
    )


def view_rotations(current_pose, center, constraints, pose_sampling=None):
    """Sample each supplied angular interval; omitted axes have no acceptance bounds."""
    sampling = dict(
        azimuth_step_deg=45,
        elevation_deg=(-45, 0, 45, 90),
        roll_deg=(0,),
        constrained_axis_samples=3,
    )
    sampling.update(pose_sampling or {})
    count = sampling["constrained_axis_samples"]
    direction = current_pose[:3, 3] - center
    az = np.degrees(np.arctan2(direction[1], direction[0]))
    el = np.degrees(np.arctan2(direction[2], np.linalg.norm(direction[:2])))
    azimuths = angle_samples(
        constraints.get("azimuth_deg"),
        np.r_[az, np.arange(-180, 180, sampling["azimuth_step_deg"])],
        periodic=True,
        count=count,
    )
    elevations = angle_samples(
        constraints.get("elevation_deg"), [el, *sampling["elevation_deg"]], count=count
    )
    for azimuth in azimuths:
        for elevation in elevations:
            base = camera_rotation(azimuth, elevation)
            close_roll = np.degrees(
                np.arctan2(current_pose[:3, 0] @ base[:, 1], current_pose[:3, 0] @ base[:, 0])
            )
            for roll in angle_samples(
                constraints.get("roll_deg"),
                [*sampling["roll_deg"], close_roll],
                periodic=True,
                count=count,
            ):
                yield (
                    camera_rotation(azimuth, elevation, roll),
                    [float(azimuth), float(elevation), float(roll)],
                )


def _view_candidates(
    root_pose,
    center,
    eef_camera,
    points,
    obstacles,
    camera,
    *,
    distance_range,
    angle_constraints,
    pose_sampling,
    depth_margin_m,
):
    """Sample camera poses and apply depth, field-of-view and occlusion screens."""
    poses = []
    distances = []
    coverage = []
    rejected = {}
    near, far = distance_range
    pose_sampling = pose_sampling or {}
    offsets = np.unique(
        np.r_[
            np.clip(
                near + np.asarray(pose_sampling.get("distance_offsets_m", [0.0, 0.1, 0.2])),
                near,
                far,
            ),
            (near + far) / 2,
            far,
        ]
    )
    camera_poses = []
    angles = []
    for rotation, orientation in view_rotations(
        root_pose, center, angle_constraints, pose_sampling
    ):
        for offset in offsets:
            pose = np.eye(4)
            pose[:3, 3] = center - rotation[:, 2] * offset
            pose[:3, :3] = rotation
            valid, why, _, fraction = evaluate_view(
                pose, points, obstacles, camera, depth_margin_m=depth_margin_m
            )
            if valid:
                poses.append(pose @ np.linalg.inv(eef_camera))
                distances.append(float(offset))
                camera_poses.append(pose)
                angles.append(orientation)
                coverage.append(fraction)
            else:
                rejected[why] = rejected.get(why, 0) + 1
    return poses, distances, camera_poses, angles, np.asarray(coverage), rejected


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
    camera_names = [name for name, camera in robot.get_parameters()["cameras"].items()
                    if camera["parent_link"] != "world"]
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
    usable, _, _, current_coverage = evaluate_view(
        root_pose, points, obstacles, camera, depth_margin_m=depth_margin_m
    )
    center = np.median(points, axis=0)
    angle_constraints = angle_constraints or {}
    poses, distances, camera_poses, angles, coverage, rejected = _view_candidates(
        root_pose,
        center,
        eef_camera,
        points,
        obstacles,
        camera,
        distance_range=distance_range,
        angle_constraints=angle_constraints,
        pose_sampling=pose_sampling,
        depth_margin_m=depth_margin_m,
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
    fingers = robot.get_parameters().get("planning_gripper_joint_names", robot.get_parameters()["gripper_joint_names"])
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
