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


def _rim_contacts(base_xy, site, support_tree, spacing):
    """Matched bottom samples must surround the center, with no large unsupported arc."""
    offsets = base_xy - (base_xy.min(axis=0) + base_xy.max(axis=0)) / 2
    distance, _ = support_tree.query(offsets + site)
    contacts = offsets[distance <= spacing]
    if len(contacts) < 4:
        return False
    angles = np.sort(np.arctan2(contacts[:, 1], contacts[:, 0]))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    return gaps.max() <= np.pi / 2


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
    annular=False,
    preferred_site=None,
    rim_center=None,
):
    """Sample table sites and yaw angles using the configured counts.

    Reject orientations that lack finger clearance at the fixed bottom gap.
    """
    sampling = dict(max_sites=16, yaw_samples=36, tilt_angles_deg=(0, -10, 10, -15, 15),
                    grid_spacing_m=0.04, minimum_site_gap_m=0.07)
    sampling.update(pose_sampling or {})
    drawer_region = sampling.get("drawer_region")
    if drawer_region is not None:
        bottom_gap_m = sampling["drawer_release_gap_m"]
    # Restrict the plane fit to nearby surfaces below the held object.
    heights = environment @ up
    object_heights = object_points @ up
    support_points = environment[
        (heights >= object_heights.min() - 0.5) & (heights < np.median(object_heights) - 0.01)
    ]
    if target_points is not None:
        support_points = np.asarray(target_points)
    if annular:
        # The box includes desk depth visible through the hole. Fit only the upper face.
        heights = support_points @ up
        top = np.quantile(heights, .95)
        support_points = support_points[np.abs(heights - top) <= .003]
        sampling["tilt_angles_deg"] = (0,)
    fit = fit_support_plane(support_points, gravity_axis=up, distance_tolerance=0.003)
    if fit is None or len(fit.inlier_indices) < (12 if annular else 30):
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
    if annular:
        center_of_rim = (xy.min(axis=0) + xy.max(axis=0)) / 2
        radii = np.linalg.norm(xy - center_of_rim, axis=1)
        if np.quantile(radii, .1) < .35 * np.quantile(radii, .9):
            raise ValueError("annular_rim_not_observed")
        # A depth sample represents a patch at the observed point-cloud resolution.
        spacing = max(point_radius, np.median(observed_support.query(xy, k=2)[0][:, 1]))
        match_distance = min(2 * spacing, .3 * np.quantile(radii, .9))
    try:
        hull = ConvexHull(xy if drawer_region is None else drawer_region @ axes)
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
    elif drawer_region is not None:
        boundaries = drawer_region @ axes
        gx, gy = np.meshgrid(*[np.arange(low, high, sampling["grid_spacing_m"])
                           for low, high in zip(boundaries.min(axis=0), boundaries.max(axis=0))])
        grid = np.column_stack((gx.ravel(), gy.ravel()))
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
    if preferred_site is not None:
        grid = grid[np.argsort(np.linalg.norm(grid - preferred_site @ axes, axis=1), kind="stable")]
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
            release_gap = bottom_gap_m
            if annular:
                finger_low = np.min(gripper_vertices @ local_normal) if gripper_vertices is not None else object_low
                release_gap = max(.005, robot_clearance - finger_low + object_low)
            placement_center = center_eef
            if center_on_support:
                if len(base_points) < 4:
                    continue
                base_xy = (base_points @ rotation.T) @ axes
                if np.any(np.ptp(base_xy, axis=0) < .012):
                    continue
                midpoint = (base_xy.min(axis=0) + base_xy.max(axis=0)) / 2
                placement_center = center_eef + rotation.T @ (axes @ (midpoint - center_eef @ rotation.T @ axes))
            if annular and rim_center is not None:
                placement_center = (rim_center - current_translation) @ current_rotation
            footprint = ((points_eef - placement_center) @ rotation.T) @ axes
            surface_heights = np.zeros(len(site_array))
            if annular:
                valid_sites = [_rim_contacts(base_xy, site, observed_support, match_distance)
                               for site in site_array]
            else:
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
                valid_sites = inside & supported
                if drawer_region is not None:
                    # Reject any observed obstacle directly below the falling
                    # payload, including earlier contents, cabinet lips, and walls.
                    fall_obstacles = environment[(obstacle_height > .005) &
                            (obstacle_height < bottom_gap_m + np.ptp(points_eef @ local_normal) + point_radius)]
                    valid_sites = inside.copy()
                    if len(fall_obstacles):
                        obstacle_xy = fall_obstacles @ axes
                        boundary = drawer_region @ axes
                        local = np.all((obstacle_xy >= boundary.min(axis=0) - .005)
                            & (obstacle_xy <= boundary.max(axis=0) + .005), axis=1)
                        obstacle_z = fall_obstacles[local] @ normal - height
                        obstacle_xy = obstacle_xy[local]
                        bottom_xy = ((base_points - placement_center) @ rotation.T) @ axes
                        base_tree = cKDTree(bottom_xy)
                        for i in np.flatnonzero(valid_sites):
                            relative = obstacle_xy - site_array[i]
                            near = np.all((relative >= footprint.min(axis=0)-point_radius) &
                                          (relative <= footprint.max(axis=0)+point_radius), axis=1)
                            hits = np.flatnonzero(near)[np.all(relative[near] @ equations[:, :2].T +
                                             equations[:, 2] < point_radius, axis=1)]
                            if len(hits):
                                valid_sites[i] = False
                                if not sampling.get("allow_contents_support"):
                                    continue
                                h = np.max(obstacle_z[hits])
                                # The payload must clear the observed contents at release,
                                # then rest below the measured retaining-wall top.
                                if (h > bottom_gap_m - .005 or h + np.ptp(points_eef @ local_normal)
                                    > sampling.get("drawer_wall_height_m", 0) - .004):
                                    continue
                                plate = relative[hits[obstacle_z[hits] >= h - .002]]
                                contacts = plate[base_tree.query(plate)[0] < .008]
                                if len(contacts) < 5:
                                    continue
                                try:
                                    support = ConvexHull(contacts).equations
                                except QhullError:
                                    continue
                                # The convex hull of measured load-bearing contacts
                                # must surround the projected center of the payload.
                                centroid = np.mean(footprint, axis=0)
                                if np.max(support[:, :2] @ centroid + support[:, 2]) < -.001:
                                    valid_sites[i] = True
                                    surface_heights[i] = h
            for site_index in np.flatnonzero(valid_sites).tolist():
                site = site_array[site_index]
                translation = axes @ site - rotation @ placement_center
                translation += normal * (height + release_gap - (object_low + translation @ normal))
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
                        preferred_distance_m=(float(np.linalg.norm(site - preferred_site @ axes))
                                              if preferred_site is not None else None),
                        yaw_deg=float(np.rad2deg(yaw)),
                        release_tilt_deg=tilt_deg,
                        object_plane_gap_m=release_gap,
                        contents_support_height_m=float(surface_heights[site_index]),
                    )
                )
    if not height_feasible:
        raise ValueError("release_height_exceeds_allowance")
    if not poses:
        if drawer_region is not None and not sampling.get("allow_contents_support"):
            return placement_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                support_normal=support_normal, gripper_vertices=gripper_vertices, target_points=target_points,
                pose_sampling=dict(sampling, allow_contents_support=True, grid_spacing_m=.005,
                                   minimum_site_gap_m=.004, max_sites=1200),
                preferred_site=preferred_site)
        raise ValueError("no_observed_table_site")
    return (
        np.array(poses),
        np.array(clearance),
        dict(
            table_plane=np.r_[normal, -height].tolist(),
            support_geometry_mode="annular_rim_contacts" if annular else "estimated_payload_extent",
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
