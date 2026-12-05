"""Sample placement poses on an observed support surface."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation
from roboeden_pointcloud import fit_support_plane


def _align_vectors(source, target):
    a, b = np.asarray(source, float), np.asarray(target, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    length = np.linalg.norm(axis)
    if length < 1e-9:
        if a @ b > 0:
            return np.eye(3)
        axis = np.cross(a, np.eye(3)[np.argmin(abs(a))])
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(axis / length * np.arctan2(length, a @ b)).as_matrix()


def placement_candidates(
    environment,
    object_points,
    T_root_eef,
    attachment,
    up,
    point_radius,
    *,
    support_normal,
    gripper_vertices=None,
    bottom_gap_m=0.020,
    target_points=None,
    pose_sampling=None,
    center_on_support=False,
):
    """Sample table sites and yaw angles using the configured counts.

    Reject orientations that lack finger clearance at the fixed bottom gap.
    """
    sampling = dict(max_sites=16, yaw_samples=36, tilt_angles_deg=(0, -10, 10, -15, 15),
                    grid_spacing_m=0.04, minimum_site_gap_m=0.07)
    sampling.update(pose_sampling or {})
    # Restrict the plane fit to nearby surfaces below the held object.
    heights = environment @ up
    object_heights = object_points @ up
    support_points = environment[
        (heights >= object_heights.min() - 0.5) & (heights < np.median(object_heights) - 0.01)
    ]
    if target_points is not None:
        support_points = np.asarray(target_points)
    fit = fit_support_plane(support_points, gravity_axis=up, distance_tolerance=0.003)
    if fit is None or len(fit.inlier_indices) < 30:
        raise ValueError("table_plane_not_found")
    table = support_points[fit.inlier_indices]
    normal = fit.plane[:3]
    # Least-squares refinement of the detected horizontal slab.
    _, _, vh = np.linalg.svd(table - table.mean(axis=0), full_matrices=False)
    refined = vh[-1]
    if refined @ up < 0:
        refined = -refined
    if refined @ up >= np.cos(np.deg2rad(10)):
        normal = refined
    height = float(np.median(table @ normal))
    support_normal = np.asarray(support_normal, float)
    if (
        support_normal.shape != (3,)
        or not np.isfinite(support_normal).all()
        or np.linalg.norm(support_normal) < 1e-9
    ):
        raise ValueError("invalid_support_normal")
    support_normal = support_normal / np.linalg.norm(support_normal)
    center = np.mean(object_points, axis=0)
    correction = _align_vectors(-support_normal, -normal)
    tangent = _align_vectors([0, 0, 1], normal)
    axes = tangent[:, :2]
    xy = table @ axes
    observed_support = cKDTree(xy)
    try:
        hull = ConvexHull(xy)
    except QhullError as error:
        raise ValueError("support_geometry_degenerate") from error
    polygon = hull.equations
    center_xy = center @ axes
    # Build candidate sites on the observed plane.
    if center_on_support:
        if target_points is None:
            raise ValueError("centered_placement_requires_target_support")
        # Use the observed support bounds independently of the sampling grid.
        grid = (xy.min(axis=0) + xy.max(axis=0))[None] / 2
    else:
        spacing = sampling["grid_spacing_m"]
        grid = np.unique(np.round(xy / spacing).astype(int), axis=0) * spacing
    edge_clearance = -np.max(grid @ polygon[:, :2].T + polygon[:, 2], axis=1)
    sites = []
    radius = float(np.max(np.linalg.norm((object_points - center) @ axes, axis=1))) + 0.015
    obstacle_height = environment @ normal - height
    object_height = np.ptp(object_points @ normal)
    obstacles = environment[
        (obstacle_height > 0.015) & (obstacle_height <= object_height + bottom_gap_m + 0.015)
    ]
    obstacle_tree = cKDTree(obstacles @ axes) if len(obstacles) else None
    crowded = np.zeros(len(grid), bool) if obstacle_tree is None else obstacle_tree.query(grid)[0] < radius
    # Approximate clearance orders attempts; exact 3-D checks decide feasibility.
    grid = grid[
        np.lexsort((np.linalg.norm(grid - center_xy, axis=1), -np.minimum(edge_clearance, 0.1), crowded))
    ]
    for site in grid:
        if np.max(polygon[:, :2] @ site + polygon[:, 2]) > 0:
            continue
        if any(np.linalg.norm(site - old) < sampling["minimum_site_gap_m"] for old in sites):
            continue
        sites.append(site)
        if len(sites) == sampling["max_sites"]:
            break
    if not sites:
        raise ValueError("no_observed_table_site")
    # Payload spheres expressed in EEF; rotating these never shrinks the cover.
    eef_object = attachment["T_eef_object"]
    balls = attachment["spheres"]
    payload = balls[:, :3] @ eef_object[:3, :3].T + eef_object[:3, 3]
    current_rotation = T_root_eef[:3, :3]
    current_translation = T_root_eef[:3, 3]
    points_eef = (object_points - current_translation) @ current_rotation
    center_eef = (center - current_translation) @ current_rotation
    poses, clearance, descriptions = [], [], []
    robot_clearance = point_radius + 0.002  # IK tolerance and execution reserve.
    # Compute the footprint once per orientation and query all sites together.
    # Yaw rotates each signed lean direction around the support normal.
    site_array = np.asarray(sites)
    aligned_rotation = correction @ current_rotation
    base_heights = points_eef @ (normal @ aligned_rotation)
    base_points = points_eef[base_heights <= base_heights.min() + .006]
    height_feasible = False
    for tilt_deg in sampling["tilt_angles_deg"]:
        tilt = Rotation.from_rotvec(axes[:, 0] * np.deg2rad(tilt_deg)).as_matrix()
        for yaw in np.arange(sampling["yaw_samples"]) * (2 * np.pi / sampling["yaw_samples"]):
            rotation = Rotation.from_rotvec(normal * yaw).as_matrix() @ tilt @ aligned_rotation
            local_normal = normal @ rotation
            object_low = float(np.min(points_eef @ local_normal))
            if gripper_vertices is not None:
                finger_gap = bottom_gap_m + np.min(gripper_vertices @ local_normal) - object_low
                if finger_gap < robot_clearance - 1e-9:
                    continue
            height_feasible = True
            placement_center = center_eef
            if center_on_support:
                if len(base_points) < 4:
                    continue
                base_xy = (base_points @ rotation.T) @ axes
                if np.any(np.ptp(base_xy, axis=0) < .012):
                    continue
                midpoint = (base_xy.min(axis=0) + base_xy.max(axis=0)) / 2
                placement_center = center_eef + rotation.T @ (axes @ (midpoint - center_eef @ rotation.T @ axes))
            footprint = ((points_eef - placement_center) @ rotation.T) @ axes
            try:
                footprint_hull = ConvexHull(footprint)
            except QhullError:
                continue
            bounds = footprint.min(axis=0), footprint.max(axis=0)
            gx, gy = np.meshgrid(np.arange(bounds[0][0], bounds[1][0] + .01, .01),
                                 np.arange(bounds[0][1], bounds[1][1] + .01, .01))
            interior = np.column_stack((gx.ravel(), gy.ravel()))
            equations = footprint_hull.equations
            interior = interior[np.all(interior @ equations[:, :2].T + equations[:, 2] <= 1e-8, axis=1)]
            samples = np.vstack((footprint[footprint_hull.vertices], interior))[None] + site_array[:, None]
            # A center inside a convex hull does not establish footprint support.
            # Reject edges and observed gaps instead of bridging them with the hull.
            inside = np.all(samples @ polygon[:, :2].T + polygon[:, 2] <= -.003, axis=(1, 2))
            supported = (observed_support.query(samples)[0] <= .018).all(axis=1)
            for site_index in np.flatnonzero(inside & supported).tolist():
                site = site_array[site_index]
                translation = axes @ site - rotation @ placement_center
                translation += normal * (height + bottom_gap_m - (object_low + translation @ normal))
                target = np.eye(4)
                target[:3, :3] = rotation
                target[:3, 3] = translation
                lowest_ball = np.min((payload @ rotation.T + translation) @ normal - balls[:, 3])
                gap = max(0.012, height + point_radius + 0.004 - lowest_ball)
                poses.append(target)
                clearance.append(gap)
                descriptions.append(
                    dict(
                        site=site.tolist(),
                        site_index=site_index,
                        yaw_deg=float(np.rad2deg(yaw)),
                        release_tilt_deg=tilt_deg,
                        object_plane_gap_m=bottom_gap_m,
                    )
                )
    if not height_feasible:
        raise ValueError("release_height_exceeds_allowance")
    if not poses:
        raise ValueError("no_observed_table_site")
    return (
        np.array(poses),
        np.array(clearance),
        dict(
            table_plane=np.r_[normal, -height].tolist(),
            support_geometry_mode="estimated_payload_extent",
            table_points=len(table),
            object_points=len(object_points),
            attitude_correction_deg=float(np.rad2deg(np.arccos(np.clip(support_normal @ normal, -1, 1)))),
            object_plane_gap_m=bottom_gap_m,
            robot_plane_clearance_m=robot_clearance,
            sites=[s.tolist() for s in sites],
            center_on_support=bool(center_on_support),
            samples=descriptions,
        ),
    )
