"""Center a held tapered bowl above the observed mouth of an upright bowl."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .placement import _align_vectors


def _rim(points, axis):
    """Fit a circle to the outer contour of the top few millimeters."""
    tangent = np.eye(3)[np.argmin(abs(axis))]
    tangent -= tangent.dot(axis) * axis
    tangent /= np.linalg.norm(tangent)
    basis = np.column_stack((tangent, np.cross(axis, tangent)))
    elevations = points @ axis
    height = np.quantile(elevations, .985)
    cap = points[(elevations >= height - .005) & (elevations <= height + .006)] @ basis
    if len(cap) < 6:
        raise ValueError("support_geometry_degenerate")
    try:
        edge = cap[ConvexHull(cap).vertices]
    except QhullError as exc:
        raise ValueError("support_geometry_degenerate") from exc
    # Center the coordinates before algebraic least squares for numerical stability.
    origin = edge.mean(axis=0)
    xy = edge - origin
    center = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))],
                             np.sum(xy * xy, axis=1), rcond=None)[0][:2]
    radius = np.median(np.linalg.norm(xy - center, axis=1))
    return basis @ (center + origin) + height * axis, radius, height


def bowl_candidates(environment, object_points, T_root_eef, attachment, up, point_radius, *,
                    support_normal, target_points, pose_sampling, center_on_support,
                    gripper_vertices=None):
    points = np.asarray(object_points, float)
    receiver = np.asarray(target_points, float)
    if len(points) < 16 or len(receiver) < 16:
        raise ValueError("support_geometry_degenerate")
    # Empty space spans the open mouth. The widest upward-facing hull facet
    # bridges the rim and gives its current tilt, including slip after grasp.
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("support_geometry_degenerate") from exc
    triangles = points[hull.simplices]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    normals = hull.equations[:, :3]
    facing = (normals @ support_normal > .45) & (normals @ up > .4)
    if not facing.any():
        raise ValueError("support_geometry_degenerate")
    axis = normals[np.argmax(np.where(facing, areas, -1))]
    held_center, held_radius, held_top = _rim(points, axis)
    dest_center, dest_radius, dest_top = _rim(receiver, up)
    depth = held_top - np.quantile(points @ axis, .015)
    bottom_band = points[(points @ axis) <= held_top - .8 * depth] - held_center
    bottom_radius = np.quantile(np.linalg.norm(bottom_band - np.outer(bottom_band @ axis, axis), axis=1), .8)
    if min(held_radius, dest_radius, depth) <= 0 or bottom_radius > dest_radius + .004:
        raise ValueError("support_geometry_degenerate")

    current_rotation = T_root_eef[:3, :3]
    local_center = current_rotation.T @ (held_center - T_root_eef[:3, 3])
    aligned = _align_vectors(axis, up) @ current_rotation
    poses, samples, gaps = [], [], []
    # Release with the bottom aligned just above the lip. The tapered walls
    # guide the empty bowl into the receiver under gravity after opening.
    for clearance in (.007, .015, .025):
        for angle in np.arange(pose_sampling["yaw_samples"]) * (2 * np.pi / pose_sampling["yaw_samples"]):
            rotation = Rotation.from_rotvec(up * angle).as_matrix() @ aligned
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = dest_center + up * (depth + clearance) - rotation @ local_center
            poses.append(pose)
            gaps.append(.055)
            samples.append(dict(site_index=0, bottom_lip_clearance_m=clearance, yaw_deg=np.rad2deg(angle)))
    return np.asarray(poses), np.asarray(gaps), dict(
        samples=samples, table_plane=[*up, -dest_top], sites=[dest_center.tolist()],
        held_center=held_center.tolist(), held_axis=axis.tolist(), held_depth_m=depth,
        held_radius_m=held_radius, bottom_radius_m=bottom_radius, receiver_radius_m=dest_radius,
        receiver_center=dest_center.tolist())
