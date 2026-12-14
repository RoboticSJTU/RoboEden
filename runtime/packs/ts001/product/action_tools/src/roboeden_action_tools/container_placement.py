"""Plan a gravity release through an observed circular, upward-facing opening."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .placement import _align_vectors


def measure_opening(points, axes, up):
    """Find a level circular rim with depth around its circumference and below it."""
    xy = points @ axes
    z = points @ up
    if len(z) < 40 or np.ptp(z) < .012:
        raise ValueError("container_opening_unverified")
    rng = np.random.default_rng(73)
    span = np.linalg.norm(np.ptp(xy, axis=0))
    best = None
    levels = np.arange(np.quantile(z, .995), np.quantile(z, .10) + .008, -.003)
    for level in levels:
        ring = xy[np.abs(z - level) <= .0028]
        if len(ring) < 16:
            continue
        # Three-point hypotheses resist a block protruding above a partly occupied bowl.
        triples = ring[rng.integers(len(ring), size=(96, 3))]
        systems = 2 * (triples[:, 1:] - triples[:, :1])
        valid = np.abs(np.linalg.det(systems)) > 1e-5
        if not valid.any():
            continue
        rhs = (triples[:, 1:] ** 2 - triples[:, :1] ** 2).sum(axis=2)
        centers = np.linalg.solve(systems[valid], rhs[valid, :, None])[..., 0]
        radii = np.linalg.norm(triples[valid, 0] - centers, axis=1)
        # The rim belongs to the entire boxed container. Reject a small arc
        # formed by one corner of an occupant and one side of the actual lip.
        elevated = xy[(z >= level - .012) & (z <= level + .004)]
        width = np.min(np.ptp(np.quantile(elevated, [.03, .97], axis=0), axis=0))
        for center, radius in zip(centers, radii):
            if radius < max(.018, width * .36) or radius > span * .58:
                continue
            delta = ring - center
            radial = np.linalg.norm(delta, axis=1)
            boundary = delta[np.abs(radial - radius) < .003]
            if len(boundary) < 16:
                continue
            angles = np.arctan2(boundary[:, 1], boundary[:, 0])
            coverage = np.count_nonzero(np.histogram(angles, bins=16, range=(-np.pi, np.pi))[0])
            if coverage < 12:
                continue
            all_radial = np.linalg.norm(xy - center, axis=1)
            inside = all_radial < .75 * radius
            if inside.sum() < 12 or np.quantile(z[inside], .2) > level - .008:
                continue
            # A plane spanning the candidate boundary is not a rim.
            # Test the band immediately inside the lip. Contents can occupy
            # the center at lip height while leaving this annulus open.
            inner_band = (radial > .65 * radius) & (radial < .90 * radius)
            if inner_band.sum() > len(boundary) * .65:
                continue
            score = (coverage, len(boundary))
            if best is None or score > best[0]:
                best = (score, center, radius, level)
        if best is not None:
            break
    if best is None:
        raise ValueError("container_opening_unverified")
    _, center, radius, level = best
    return center, radius, level


def _observed_opening(points, axes, up, previous_rims):
    """Associate a past opening only when the current boxed depth still shows its lip."""
    xy, z = points @ axes, points @ up
    best_match = None
    for rim in previous_rims:
        center3 = np.asarray(rim["center_root"])
        center, level, radius = center3 @ axes, center3 @ up, rim["radius_m"]
        delta = xy - center
        radial = np.linalg.norm(delta, axis=1)
        matches = (abs(radial - radius) < .004) & (abs(z - level) < .005)
        if matches.sum() < 16:
            continue
        angles = np.arctan2(delta[matches, 1], delta[matches, 0])
        covered = np.histogram(angles, bins=16, range=(-np.pi, np.pi))[0] > 0
        # Opposed arc samples constrain both sides of the circle. A small
        # visible sliver is insufficient evidence that the bowl stayed put.
        if covered.sum() < 10 or (covered[:8] & covered[8:]).sum() < 3:
            continue
        basin = (radial < radius * .78) & (z < level - .008)
        if basin.sum() < 4:
            continue
        score = (int(covered.sum()), int(matches.sum()))
        if best_match is None or score > best_match[0]:
            best_match = (score, center, radius, float(np.median(z[matches])))
    if best_match is None:
        return (*measure_opening(points, axes, up), "current_depth")
    _, center, radius, level = best_match
    return center, radius, level, "current_depth_revalidated_prior"


def _reach_orientations(center, axes, up):
    """Point the tool outward from its base while varying wrist roll independently.

    A vertical tool constrains the wrist center to nearly the payload's radius.
    An outward-pointing tool can place the same payload nearer the reach boundary.
    Each orientation still needs its own hull, support and collision checks.
    """
    outward = axes @ center
    if np.linalg.norm(outward) < .001:
        outward = axes[:, 0]
    outward = outward / np.linalg.norm(outward)
    for azimuth in (0., -32., 32.):
        radial = Rotation.from_rotvec(up * np.deg2rad(azimuth)).apply(outward)
        tangent = np.cross(up, radial)
        for tilt in (32., 50., 68.):
            angle = np.deg2rad(tilt)
            approach = radial * np.sin(angle) - up * np.cos(angle)
            frame = np.column_stack((tangent, np.cross(approach, tangent), approach))
            for roll in np.arange(0., 360., 15.):
                turn = Rotation.from_rotvec(approach * np.deg2rad(roll)).as_matrix()
                yield turn @ frame, dict(wrist_tilt_deg=tilt, wrist_azimuth_deg=azimuth,
                                         wrist_roll_deg=float(roll))


def container_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                         *, support_normal, target_points, gripper_vertices=None,
                         pose_sampling=None, expanded_release=False, previous_rims=(), **_):
    """Require observed interior support, projected payload fit and an unoccupied drop column."""
    axes = _align_vectors([0, 0, 1], up)[:, :2]
    xy = target_points @ axes
    z = target_points @ up
    center, rim_radius, rim_z, rim_source = _observed_opening(target_points, axes, up, previous_rims)
    radius = rim_radius - .004  # Reserve the observed lip thickness and localization error.
    radial = np.linalg.norm(xy - center, axis=1)
    interior = radial < radius
    # Contents may cover the central floor. Use depth below the rim from the
    # inner basin, rejecting the exterior/table points at the far wall.
    basin = z[(radial < radius * .78) & (z < rim_z - .010)]
    if len(basin) < 4:
        raise ValueError("container_basin_depth_unverified")
    floor = float(np.quantile(basin, .35))
    # A fused cloud includes the exterior wall behind the rim and sometimes the
    # tabletop below the bowl. Estimate the upper wall surface in azimuthal
    # sectors at each radius. A single occupied sector cannot raise the median
    # across sectors. Include adjacent radii for voxelization of a steep wall.
    bands = np.minimum((radial / radius * 8).astype(int), 7)
    direction = np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
    sectors = np.minimum(((direction + np.pi) / (2*np.pi) * 12).astype(int), 11)
    surface = np.full(8, floor)
    for band in range(8):
        high_radius = radius * (band + 1) / 8 + .004
        low_radius = radius * band / 8
        ring = (radial >= low_radius) & (radial <= high_radius)
        sector_heights = [np.max(z[ring & (sectors == k)]) for k in range(12)
                          if (ring & (sectors == k)).any()]
        if len(sector_heights) >= 5:
            surface[band] = max(floor, min(rim_z, np.median(sector_heights)))
    # A high surface spanning the central cavity is itself evidence of contents,
    # even if it occupies most azimuthal sectors.
    central = (radial < radius * .70) & (z > rim_z - .006) & (z > floor + .012)
    occupied = interior & ((z > surface[bands] + .009) | central)
    occupied_xy = xy[occupied]
    visible = cKDTree(xy[interior & (z < rim_z - .004)])
    object_center = (object_points.max(axis=0) + object_points.min(axis=0)) / 2
    local = (object_points - T_root_eef[:3, 3]) @ T_root_eef[:3, :3]
    center_local = (object_center - T_root_eef[:3, 3]) @ T_root_eef[:3, :3]
    aligned = _align_vectors(support_normal, up) @ T_root_eef[:3, :3]
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    sites = np.vstack([center + directions * (radius * r) for r in (.48, .30, .14)] + [center[None]])
    poses, samples = [], []
    rejected = dict(rim=0, depth=0, occupied=0, drop=0)
    diagnostics = dict(rim_source=rim_source, rim_radius_m=float(rim_radius),
                       rim_center_root=(axes @ center + up * rim_z).tolist(),
                       observed_floor_height_m=floor, observed_target_points=len(target_points),
                       occupied_points=int(occupied.sum()), interior_points=int(interior.sum()),
                       payload_span_root_m=np.ptp(object_points, axis=0).tolist(), rejected=rejected)
    yaw_count = (pose_sampling or {}).get("yaw_samples", 24)
    expanded = list(_reach_orientations(center, axes, up)) if expanded_release else None
    orientations = expanded or [
        (Rotation.from_rotvec(up * yaw).as_matrix() @ aligned,
         dict(yaw_deg=float(np.rad2deg(yaw))))
        for yaw in np.linspace(0, 2 * np.pi, yaw_count, endpoint=False)
    ]
    for rotation, angles in orientations:
        footprint = ((local - center_local) @ rotation.T) @ axes
        try:
            hull = ConvexHull(footprint)
        except QhullError:
            continue
        outline = footprint[hull.vertices]
        low = float(np.min(local @ rotation.T @ up))
        # Limit the drop and keep the fingers clear of an observed rim.
        lowest = rim_z + max(.008, point_radius + .003)
        if gripper_vertices is not None:
            lowest = max(lowest, rim_z + point_radius + .004 + low
                         - float(np.min(gripper_vertices @ rotation.T @ up)))
        if lowest - floor > .14:
            rejected["drop"] += len(sites)
            continue
        for index, site in enumerate(sites):
            if np.max(np.linalg.norm(site + outline - center, axis=1)) > radius:
                rejected["rim"] += 1
                continue
            if np.max(visible.query(np.vstack((site, site + .75 * outline)))[0]) > .018:
                rejected["depth"] += 1
                continue
            if len(occupied_xy):
                # Expanded payload footprint must be free during gravity descent.
                margins = (occupied_xy - site) @ hull.equations[:, :2].T + hull.equations[:, 2]
                if np.any(np.max(margins, axis=1) < .003):
                    rejected["occupied"] += 1
                    continue
            t = axes @ site - rotation @ center_local
            t += up * (lowest - low - t @ up)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation, t
            poses.append(pose)
            samples.append(dict(site_index=index, site=site.tolist(), **angles,
                                bottom_above_rim_m=float(lowest - rim_z)))
    if (not poses or expanded_release) and len(occupied_xy) >= 6:
        tilted_poses, tilted_samples = _supported_edge_releases(
            xy, z, center, radius, rim_z, floor, occupied, axes, up, local,
            center_local, aligned, gripper_vertices, point_radius, directions, yaw_count, expanded)
        poses.extend(tilted_poses)
        samples.extend(tilted_samples)
        diagnostics["supported_edge_sites"] = len(tilted_poses)
        if not poses:
            poses, samples = _supported_edge_releases(
                xy, z, center, radius, rim_z, floor, occupied, axes, up, local,
                center_local, aligned, gripper_vertices, point_radius, directions,
                yaw_count, expanded, on_contents=True)
            diagnostics["supported_contents_sites"] = len(poses)
    if not poses:
        error = ValueError("no_free_container_site")
        error.diagnostics = diagnostics
        raise error
    return np.array(poses), np.full(len(poses), .035), dict(
        diagnostics, table_plane=np.r_[up, -rim_z].tolist(), samples=samples)

def _supported_edge_releases(xy, z, center, radius, rim, floor, occupied, axes, up,
                             local, center_local, aligned, gripper, point_radius,
                             directions, yaw_count, expanded=None, on_contents=False):
    """Find a tilted resting pose supported by both an interior object and the bowl.

    Predict the first vertical contact of the full observed payload hull. Require
    depth-supported contact near both sides of its projected center and a lower
    portion inside the rim. The controller releases above the predicted contact.
    """
    basis = np.column_stack((axes, up))
    centered = local - center_local
    hull = ConvexHull(centered)
    vertices = centered[hull.vertices]
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    below_rim = .004
    shell = np.linalg.norm(xy - center, axis=1) <= radius + .007
    xy, z, occupied = xy[shell], z[shell], occupied[shell]
    poses, samples = [], []
    for index, direction in enumerate(directions):
        orientations = expanded
        if orientations is None:
            tilt_axis = np.cross(up, axes @ direction)
            orientations = [
                (Rotation.from_rotvec(tilt_axis * np.deg2rad(tilt)).as_matrix()
                 @ Rotation.from_rotvec(up * yaw).as_matrix() @ aligned,
                 dict(yaw_deg=float(np.rad2deg(yaw)), tilt_deg=tilt))
                for tilt in ((0., 20., 38.) if on_contents else (20., 38., 55.))
                for yaw in np.linspace(0, 2*np.pi, min(yaw_count, 12), endpoint=False)
            ]
        for rotation, angles in orientations:
            pose_basis = basis.T @ rotation
            cloud = vertices @ pose_basis.T
            planes = normals @ pose_basis.T
            bottom = planes[:, 2] < -1e-5
            equations = ConvexHull(cloud[:, :2]).equations
            for ratio in ((0., .18, .32) if on_contents else (.32, .48, .62)):
                site = center + direction * radius * ratio
                delta = xy - site
                under = np.max(delta @ equations[:, :2].T + equations[:, 2], axis=1) < .0005
                if not (under & occupied).any() or (not on_contents and not (under & ~occupied).any()):
                    continue
                lower_envelope = np.max((delta[under] @ planes[bottom, :2].T + offsets[bottom])
                                         / -planes[bottom, 2], axis=1)
                endpoints = z[under] - lower_envelope
                resting = endpoints.max()
                heights = cloud[:, 2] + resting
                if heights.min() > rim - below_rim or heights.min() < floor - .008:
                    continue
                # Include hull edge intersections with the rim horizontal plane.
                below = heights <= rim
                edges = hull.simplices[:, [0,1,1,2,2,0]].reshape(-1,2)
                all_xyz = centered @ pose_basis.T
                a, b = all_xyz[edges[:,0]], all_xyz[edges[:,1]]
                crossed = (a[:,2]+resting < rim) != (b[:,2]+resting < rim)
                a,b = a[crossed],b[crossed]
                section = a[:,:2] + (b[:,:2]-a[:,:2])*(
                    (rim-resting-a[:,2])/(b[:,2]-a[:,2]))[:,None]
                lower_xy = np.vstack((cloud[below,:2], section))
                if np.max(np.linalg.norm(lower_xy + site-center,axis=1)) > radius + .002:
                    continue
                contacts = endpoints >= resting - max(.0045, point_radius)
                support = delta[under][contacts]
                parts = occupied[under][contacts]
                if len(support) < 3 or not parts.any() or (parts.all() and not on_contents):
                    continue
                try:
                    support_hull = ConvexHull(support).equations
                except QhullError:
                    continue
                # Projected estimated center must have depth near it on multiple
                # sides. Allow half a depth voxel for the surface samples.
                if np.max(support_hull[:, 2]) > (-.001 if on_contents else .003):
                    continue
                release = resting + .010
                if gripper is not None:
                    finger_low = np.min((gripper-center_local) @ pose_basis[2])
                    release = max(release, rim + point_radius + .003 - finger_low)
                if release-resting > .040:
                    continue
                pose = np.eye(4)
                pose[:3,:3] = rotation
                pose[:3,3] = axes @ site + up*release - rotation @ center_local
                poses.append(pose)
                samples.append(dict(site_index=index, site=site.tolist(), **angles,
                    landing="contents" if on_contents else "bowl_and_contents", observed_contact_points=len(support),
                    predicted_lowest_above_floor_m=float(heights.min()-floor),
                    predicted_lowest_below_rim_m=float(rim-heights.min()),
                    predicted_release_drop_m=float(release-resting),
                    bottom_above_rim_m=float(cloud[:,2].min()+release-rim)))
    return poses, samples
