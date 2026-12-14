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


def round_support_face(points, up):
    """Fit the highest broad face of a boxed disk, including a tilted annulus."""
    if len(points) < 30:
        raise ValueError("table_plane_not_found")
    rng = np.random.default_rng(0)
    cloud = points if len(points) <= 1600 else points[rng.choice(len(points), 1600, replace=False)]
    triples = cloud[rng.integers(len(cloud), size=(160, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    magnitude = np.linalg.norm(normals, axis=1)
    valid = magnitude > 1e-6
    normals = normals[valid] / magnitude[valid, None]
    origins = triples[valid, 0]
    normals *= np.where(normals @ up < 0, -1., 1.)[:, None]
    allowed = normals @ up > np.cos(np.deg2rad(40))
    normals, origins = normals[allowed], origins[allowed]
    if not len(normals):
        raise ValueError("table_plane_not_found")
    heights = np.sum(normals * origins, axis=1)
    distances = cloud @ normals.T - heights
    scores = np.sum(abs(distances) <= .0013, axis=0)
    scores[np.mean(distances > .0025, axis=0) > .1] = 0
    i = np.argmax(scores)
    if scores[i] < 25:
        raise ValueError("table_plane_not_found")
    table = points[abs(points @ normals[i] - heights[i]) <= .0013]
    _, _, vh = np.linalg.svd(table - table.mean(axis=0), full_matrices=False)
    normal = vh[-1] if vh[-1] @ up >= 0 else -vh[-1]
    return table, normal


def _release_orientations(sampling, axes, normal, aligned_rotation, stack):
    """Sample the object attitude, or align the wrist through an observed opening."""
    if "entry_heading" in sampling:
        inward = np.asarray(sampling["entry_heading"])
        inward = inward - normal * (normal @ inward)
        inward /= np.linalg.norm(inward)
        for angle in (0, -15, 15, -30, 30, -45, 45):
            heading = Rotation.from_rotvec(normal * np.deg2rad(angle)).apply(inward)
            sideways = np.cross(normal, heading)
            for pitch in (0, -8, 8, -20, 20, -32, 32):
                forward = Rotation.from_rotvec(sideways * np.deg2rad(pitch)).apply(heading)
                vertical = np.cross(forward, sideways)
                frame = np.column_stack((sideways, vertical, forward))
                for roll in range(0, 360, 15):
                    rotation = frame @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
                    tilt = np.rad2deg(np.arccos(np.clip(
                        normal @ rotation @ aligned_rotation.T @ normal, -1, 1)))
                    yield rotation, float(angle), float(tilt), float(roll)
        return

    angles = sampling["tilt_angles_deg"]
    if stack:
        modes = [(angle, 0.) for angle in angles]
        modes.extend((angle, axis) for axis in (45., 90., 135.) for angle in angles if angle)
    else:
        modes = [(angle, axis) for angle in angles
                 for axis in (sampling.get("tilt_axes_deg", (0,)) if angle else (0,))]
    for angle, axis_deg in modes:
        azimuth = np.deg2rad(axis_deg)
        lean_axis = axes[:, 0] * np.cos(azimuth) + axes[:, 1] * np.sin(azimuth)
        tilt = Rotation.from_rotvec(lean_axis * np.deg2rad(angle)).as_matrix()
        for yaw in np.arange(sampling["yaw_samples"]) * (2 * np.pi / sampling["yaw_samples"]):
            yield Rotation.from_rotvec(normal * yaw).as_matrix() @ tilt @ aligned_rotation, np.rad2deg(yaw), angle, axis_deg


def _shelf_front_edge(table, environment, normal, height, axes):
    """Infer the robot-facing lip of the connected coplanar support."""
    from .target_cloud import _components

    nearby = environment[np.abs(environment @ normal - height) <= .003]
    cloud = np.vstack((table, nearby))
    labels, _ = _components(cloud, .018)
    label = np.bincount(labels[:len(table)]).argmax()
    xy = cloud[labels == label] @ axes
    hull = ConvexHull(xy)
    toward_robot = -np.median(table @ axes, axis=0)
    toward_robot /= max(np.linalg.norm(toward_robot), 1.e-9)
    alignment = hull.equations[:, :2] @ toward_robot
    edges = xy[hull.simplices]
    lengths = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
    # A short occlusion bevel can face the robot more directly than the lip.
    eligible = (alignment > .6) & (lengths > .035)
    if not eligible.any():
        # Use the most exterior observed projection when the edge is fragmented.
        return np.r_[toward_robot, -np.max(xy @ toward_robot)]
    index = np.argmax(np.where(eligible, lengths * alignment**3, -1.))
    return hull.equations[index]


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
    stack=False,
    extend_footprint_support=False,
    shelf_settling_clearance=False,
    clear_sliding_door=False,
):
    """Sample table sites and yaw angles using the configured counts.

    Reject orientations that lack finger clearance at the fixed bottom gap.
    """
    sampling = dict(max_sites=16, yaw_samples=36, tilt_angles_deg=(0, -10, 10, -15, 15),
                    grid_spacing_m=0.04, minimum_site_gap_m=0.07)
    sampling.update(pose_sampling or {})
    if stack:
        sampling["tilt_angles_deg"] = (0, -15, 15, -25, 25)
        bottom_gap_m = .006
    # Restrict the plane fit to nearby surfaces below the held object.
    heights = environment @ up
    object_heights = object_points @ up
    support_points = environment[
        (heights >= object_heights.min() - 0.5) & (heights < np.median(object_heights) - 0.01)
    ]
    if target_points is not None:
        support_points = np.asarray(target_points)
    if stack:
        table, normal = round_support_face(support_points, up)
    else:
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
    shelf_front = (_shelf_front_edge(table, environment, normal, height, axes)
                   if shelf_settling_clearance else None)
    if shelf_front is not None and "entry_heading" in sampling:
        sampling["entry_heading"] = -axes @ shelf_front[:2]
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
    if extend_footprint_support:
        # Keep candidate centers in the original hint. Use additional measured
        # points only to check the part of the held footprint outside its box.
        from .target_cloud import _components
        nearby = environment[np.abs(obstacle_height) <= .003]
        nearby_xy = nearby @ axes
        reach = float(np.linalg.norm(np.ptp(object_points, axis=0))) + .018
        local = np.all((nearby_xy >= xy.min(axis=0) - reach)
                       & (nearby_xy <= xy.max(axis=0) + reach), axis=1)
        cloud = np.vstack((table, nearby[local]))
        labels, _ = _components(cloud, .018)
        # Separate coplanar surfaces must never jointly support one footprint.
        label = np.bincount(labels[:len(table)]).argmax()
        support_xy = (cloud[labels == label]) @ axes
        observed_support = cKDTree(support_xy)
        polygon = ConvexHull(support_xy).equations
        if not sites and not center_on_support:
            sites = [xy[np.argmin(np.linalg.norm(xy - np.median(xy, axis=0), axis=1))]]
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
    for rotation, yaw_deg, tilt_deg, tilt_azimuth in _release_orientations(
        sampling, axes, normal, aligned_rotation, stack
    ):
        local_normal = normal @ rotation
        object_low = float(np.min(points_eef @ local_normal))
        release_gap = bottom_gap_m
        if gripper_vertices is not None:
            finger_low = float(np.min(gripper_vertices @ local_normal))
            required_gap = robot_clearance + object_low - finger_low
            if stack:
                # Use the lowest release that clears both fingers. Bound the
                # drop by the clearance verified for inclined roll stacking.
                release_gap = max(bottom_gap_m, required_gap)
                if release_gap > 0.012:
                    continue
            elif release_gap < required_gap - 1e-9:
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
        if shelf_front is not None:
            # A payload released above the floor can tip or roll as the fingers
            # open. Reserve its drop distance plus a voxel-scale settling margin
            # between its entire near edge and the shelf lip.
            near_clearance = -(samples @ shelf_front[:2] + shelf_front[2]).max(axis=1)
            # Even a low upright load can tip toward the rail while the hand
            # withdraws. Reserve the release gap and the lateral excursion of a
            # small settling rotation over the full measured payload height.
            if clear_sliding_door:
                height_at_release = float(np.ptp(points_eef @ local_normal))
                door_margin = max(.025, release_gap + .12 * height_at_release)
                inside &= near_clearance >= door_margin
            # A low, level release on an open shelf uses its ordinary footprint.
            if release_gap > .010 or abs(tilt_deg) > 25:
                inside &= near_clearance >= release_gap + .015
        if stack:
            # A matching ring can overhang its support. Require load-bearing
            # material below the payload base on all sides of its center.
            base = ((base_points - placement_center) @ rotation.T) @ axes
            inside = np.ones(len(site_array), dtype=bool)
            supported = []
            for site in site_array:
                bearing = base[observed_support.query(base + site)[0] <= .005]
                if len(bearing) < 4:
                    supported.append(False)
                    continue
                try:
                    contact_hull = ConvexHull(bearing)
                except QhullError:
                    supported.append(False)
                    continue
                supported.append(contact_hull.equations[:, 2].max() < -.003)
        for site_index in np.flatnonzero(inside & supported).tolist():
            site = site_array[site_index]
            translation = axes @ site - rotation @ placement_center
            translation += normal * (height + release_gap - (object_low + translation @ normal))
            target = np.eye(4)
            target[:3, :3] = rotation
            target[:3, 3] = translation
            lowest_ball = np.min((payload @ rotation.T + translation) @ normal - balls[:, 3])
            gap = max(sampling.get("minimum_hover_m", 0.012),
                      height + point_radius + 0.004 - lowest_ball)
            poses.append(target)
            clearance.append(gap)
            descriptions.append(
                dict(
                    **({"required_door_inset_m": door_margin} if clear_sliding_door else {}),
                    **({"shelf_front_clearance_m": float(near_clearance[site_index])}
                       if shelf_front is not None else {}),
                    site=site.tolist(),
                    site_index=site_index,
                    yaw_deg=float(yaw_deg),
                    release_tilt_deg=tilt_deg,
                    tilt_axis_azimuth_deg=tilt_azimuth,
                    tilt_axis_deg=tilt_azimuth,
                    object_plane_gap_m=release_gap,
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
            **({"shelf_front_edge_xy": shelf_front.tolist(),
                "shelf_outward_root": (axes @ shelf_front[:2]).tolist()} if shelf_front is not None else {}),
            support_geometry_mode="estimated_payload_extent",
            table_points=len(table),
            extended_footprint_support=extend_footprint_support,
            object_points=len(object_points),
            attitude_correction_deg=float(np.rad2deg(np.arccos(np.clip(support_normal @ normal, -1, 1)))),
            object_plane_gap_m=bottom_gap_m,
            robot_plane_clearance_m=robot_clearance,
            sites=[s.tolist() for s in sites],
            support_centers_root=[(axes @ site + normal * height).tolist() for site in sites],
            center_on_support=bool(center_on_support),
            samples=descriptions,
        ),
    )
