"""Seat a tapered, circular vessel through another observed vessel's mouth."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .placement import _align_vectors
from .rim_grasp import fit_circle


def rim_profile(points, normal):
    """Fit the upper contour in a gravity- or object-aligned coordinate frame."""
    basis = _align_vectors(np.array([0., 0., 1.]), normal)
    local = np.asarray(points) @ basis
    top = np.quantile(local[:, 2], .99)
    upper = local[local[:, 2] >= top - .007, :2]
    if len(upper) < 5:
        raise ValueError("rim_depth_insufficient")
    try:
        contour = upper[ConvexHull(upper).vertices]
        center, radius = fit_circle(contour)
    except (QhullError, np.linalg.LinAlgError) as exc:
        raise ValueError("rim_depth_insufficient") from exc
    angles = np.sort(np.arctan2(contour[:, 1] - center[1], contour[:, 0] - center[0]))
    spacing = np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
    residual = np.abs(np.linalg.norm(contour - center, axis=1) - radius)
    if spacing > np.pi or np.median(residual) > .006 or radius < .012:
        raise ValueError("round_rim_unresolved")
    return np.r_[center, top] @ basis.T, radius, local, center


def nesting_candidates(target_points, object_points, T_root_eef, up, support_normal,
                       *, bottom_points=None):
    """Align the observed axes and sample yaw around the centered insertion."""
    target_center, mouth_radius, target, _ = rim_profile(target_points, up)
    held_center, held_radius, held, center = rim_profile(object_points, support_normal)
    bottom = float(np.min((object_points if bottom_points is None else bottom_points) @ support_normal))
    observed_bottom = np.quantile(held[:, 2], .01)
    height = float(held_center @ support_normal - bottom)
    # A shallow initial engagement centers the base before the fingers open.
    # Measure taper on observed surfaces, not projected bottom-extent priors.
    depth = min(.012, height * .20)
    lower = held[held[:, 2] <= max(bottom + depth, observed_bottom + .004)]
    base_radius = float(np.quantile(np.linalg.norm(lower[:, :2] - center, axis=1), .95))
    if base_radius + .003 > mouth_radius:
        raise ValueError("insufficient_observed_mouth_clearance")
    target_rim_height = float(target_center @ up)
    if target_rim_height - np.min(target[:, 2]) < depth:
        raise ValueError("receiving_vessel_too_shallow")
    release_center = target_center + (height - depth) * up
    correction = _align_vectors(support_normal, up)
    poses, samples = [], []
    for degrees in range(0, 360, 10):
        rotate = Rotation.from_rotvec(np.deg2rad(degrees) * up).as_matrix() @ correction
        pose = T_root_eef.copy()
        pose[:3, :3] = rotate @ T_root_eef[:3, :3]
        pose[:3, 3] = release_center + rotate @ (T_root_eef[:3, 3] - held_center)
        poses.append(pose)
        samples.append(dict(yaw_deg=degrees, insertion_m=depth))
    diagnostics = dict(destination_center=target_center.tolist(), held_center=held_center.tolist(),
                       held_radius_m=held_radius, mouth_radius_m=mouth_radius, base_radius_m=base_radius,
                       insertion_m=depth, estimated_height_m=height, samples=samples,
                       approach_normal=up.tolist())
    return np.asarray(poses), np.full(len(poses), max(.065, height)), diagnostics


def outside_receiving_wall(environment, target, diagnostics, up):
    """Associate neighboring fused rim voxels for payload contact during insertion.

    Target masks can omit adjacent rows of the same thin wall. Limit added
    contact rows to the upper wall's geometry and local measured sampling pitch.
    Other obstacles and the robot-only cloud retain their original coverage.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(target)
    pitch = float(np.median(tree.query(target, k=2)[0][:, 1]))
    distance = tree.query(environment)[0]
    delta = environment - np.asarray(diagnostics["destination_center"])
    z = delta @ up
    radius = np.linalg.norm(delta - z[:, None] * up, axis=1)
    rim = diagnostics["mouth_radius_m"]
    depth = diagnostics["insertion_m"]
    associated = ((distance <= min(1.55 * pitch, .010)) &
                  (z >= -depth - 2 * pitch) & (z <= pitch) &
                  (radius >= rim - 2 * pitch) & (radius <= rim + pitch))
    diagnostics["receiver_contact_added_rows"] = int(np.sum(associated & (distance > 1e-6)))
    return environment[(distance > 1e-6) & ~associated]


def rectangular_bin_candidates(target_points, object_points, T_root_eef, up, support_normal,
                               *, bottom_points, reserve_space=False, scene_points=None, preserve_tilt=False):
    """Fit the upper rectangle and align the carried dish level over its center."""
    import cv2
    basis = _align_vectors(np.array([0., 0., 1.]), up)
    local = target_points @ basis
    rim_z = np.quantile(local[:, 2], .98)
    rim = local[local[:, 2] >= rim_z - .012, :2]
    if len(rim) < 8:
        raise ValueError("bin_rim_depth_insufficient")
    center, dimensions, angle = cv2.minAreaRect(rim.astype(np.float32))
    if preserve_tilt:
        held = np.asarray(object_points) @ basis
        xy, radius = cv2.minEnclosingCircle(held[:, :2].astype(np.float32))
        held_center = np.r_[xy, np.max(held[:, 2])] @ basis.T
        support_normal = up
    else:
        held_center, radius, _, _ = rim_profile(object_points, support_normal)
    if min(dimensions) < 2 * radius + .01:
        raise ValueError("insufficient_observed_bin_clearance")
    height = held_center @ support_normal - np.min(bottom_points @ support_normal)
    floor_bound = np.quantile(local[:, 2], .04)
    # Reserve space for the rim and tapered walls, then compare feasible sites
    # against interior depth above the floor. Keep the centered option for
    # dishes that occupy most of the opening.
    theta = np.deg2rad(angle)
    axes = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    half = np.asarray(dimensions) / 2
    margin = .016
    offsets = np.maximum(half - (radius + margin), 0)
    scene = local if scene_points is None else scene_points @ basis
    interior_xy = (scene[:, :2] - center) @ axes.T
    interior = interior_xy[(np.abs(interior_xy) < half - margin).all(axis=1)
                           & (scene[:, 2] > floor_bound + .032)
                           & (scene[:, 2] <= rim_z + .04)]
    if len(interior) and not reserve_space:
        # A site away from the center also leaves a connected area for future
        # objects. Use the original center for a tight fit.
        from scipy.spatial import cKDTree
        coordinates = [np.linspace(-offset, offset, 2 * int(np.ceil(offset / .01)) + 1)
                       for offset in offsets]
        sites = np.stack(np.meshgrid(*coordinates, indexing="ij"), axis=-1).reshape(-1, 2)
        distance = cKDTree(interior).query(sites)[0]
        site = sites[np.argmax(distance)]
        center = center + site @ axes
    correction = _align_vectors(support_normal, up)
    poses, samples, gaps = [], [], []
    # Try deeper placements first, keeping robot and payload clear of all bin geometry.
    sites = [center]
    if reserve_space:
        along = np.deg2rad(angle + (90 if dimensions[1] > dimensions[0] else 0))
        axis = np.array([np.cos(along), np.sin(along)])
        offset = max(dimensions) / 4
        if offset < radius + .005:
            raise ValueError("insufficient_space_for_two_sites")
        sites = [np.asarray(center) + sign * offset * axis for sign in (-1, 1)]
        if len(interior):
            from scipy.spatial import cKDTree
            distances = cKDTree(interior).query((np.asarray(sites) - center) @ axes.T)[0]
            sites = [sites[np.argmax(distances)]]
    for index, site in enumerate(sites):
        for bottom_z in np.arange(floor_bound + .018, rim_z + .032, .018):
            release = np.r_[site, bottom_z + height] @ basis.T
            for degrees in range(0, 360, 15):
                rotate = Rotation.from_rotvec(np.deg2rad(degrees) * up).as_matrix() @ correction
                pose = T_root_eef.copy()
                pose[:3, :3] = rotate @ T_root_eef[:3, :3]
                pose[:3, 3] = release + rotate @ (T_root_eef[:3, 3] - held_center)
                poses.append(pose)
                gaps.append(max(.065, rim_z - bottom_z + .06))
                samples.append(dict(site_index=index, yaw_deg=degrees, bottom_relative_rim_m=float(bottom_z-rim_z)))
    return np.asarray(poses), np.asarray(gaps), dict(samples=samples, bin_dimensions_m=dimensions, release_sites_xy_m=np.asarray(sites).tolist(),
                                                    approach_normal=up.tolist())
