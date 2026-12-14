"""Recover the envelope of a thin held cylinder from its current face and side."""
import numpy as np
from scipy.spatial import cKDTree


def _visible_surface(snapshot, cluster):
    tree = cKDTree(cluster)
    measured = []
    for frame in snapshot.images.values():
        transform = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
        camera = cluster @ transform[:3, :3].T + transform[:3, 3]
        if camera[:, 2].min() <= .015:
            continue
        projection = camera @ frame.K.T
        pixels = projection[:, :2] / projection[:, 2, None] - frame.pixel_center_offset
        size = np.array(frame.depth.shape[::-1])
        lo = np.maximum(0, np.floor(pixels.min(0)) - 25).astype(int)
        hi = np.minimum(size, np.ceil(pixels.max(0)) + 25).astype(int)
        if min(hi - lo) < 1:
            continue
        v, u = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
        z = frame.depth[v, u]
        valid = np.isfinite(z) & (z > 0)
        v, u, z = v[valid], u[valid], z[valid]
        rays = np.column_stack((u + frame.pixel_center_offset, v + frame.pixel_center_offset,
                                np.ones(len(u)))) @ np.linalg.inv(frame.K).T
        points = (rays * z[:, None] - transform[:3, 3]) @ transform[:3, :3]
        distance = tree.query(points)[0]
        seed = distance < .008
        if seed.sum() < 80:
            continue
        rgb = frame.rgb[v, u].astype(float)
        color = rgb / np.maximum(1, rgb.sum(1, keepdims=True))
        appearance = np.median(color[seed], axis=0)
        # Low saturation cannot separate the object from the body or background.
        if np.ptp(appearance) < .12:
            continue
        matching = (distance < .030) & (np.linalg.norm(color - appearance, axis=1) < .085)
        measured.extend(points[matching])
    return np.asarray(measured)


def fit_cylinder(points, cluster, prior, up):
    """Require a planar cap plus a concentric cylindrical side spanning an arc."""
    if len(points) < 140:
        return None
    _, neighbors = cKDTree(points).query(points, k=10)
    patch = points[neighbors]
    _, singular, frames = np.linalg.svd(patch - patch.mean(1)[:, None], full_matrices=False)
    normals = frames[:, -1, :]
    planar = normals[singular[:, -1] < .1 * singular[:, 1]]
    if len(planar) < 100:
        return None
    candidates = planar[np.linspace(0, len(planar) - 1, min(120,len(planar))).astype(int)]
    votes = np.sum(abs(planar @ candidates.T) > .999, axis=0)
    axis = candidates[np.argmax(votes)]
    if votes.max() < max(45, .09 * len(planar)) or abs(axis @ up) < .75:
        return None
    if axis @ up < 0:
        axis = -axis
    basis = np.linalg.svd(axis[None], full_matrices=True)[2][1:].T
    side = (abs(normals @ axis) < .08) & (singular[:, -1] < .1 * singular[:, 1])
    if side.sum() < 80:
        return None
    xy, directions = points @ basis, normals[side] @ basis
    tangent = np.column_stack((directions[:, 1], -directions[:, 0]))
    center, _, rank, values = np.linalg.lstsq(tangent, (xy[side]*tangent).sum(1), rcond=None)
    if rank != 2 or values.min() / values.max() < .23:
        return None
    r = np.linalg.norm(xy - center, axis=1)
    radius = np.median(r[side])
    if radius <= .010 or np.quantile(abs(r[side]-radius), .95) > .0015 or r.max() > radius + .0025:
        return None
    arc = np.arctan2((xy[side] - center)[:, 1], (xy[side] - center)[:, 0])
    gaps = np.diff(np.r_[np.sort(arc), np.min(arc) + 2*np.pi])
    if gaps.max() > np.deg2rad(260):
        return None
    heights = points @ axis
    thickness = np.ptp(heights)
    if thickness < .003 or thickness > .85 * radius or np.ptp(prior @ axis) < 2 * thickness:
        return None
    # A second material, appendage or disconnected surface in current robot-
    # filtered depth invalidates this completion beyond the fused resolution.
    low, high = heights.min(), heights.max()
    observed_r = np.linalg.norm(cluster @ basis - center, axis=1)
    z = cluster @ axis
    if observed_r.max() > radius + .006 or z.min() < low - .006 or z.max() > high + .006:
        return None
    # Cylinder is extended across its occluded azimuth with a depth reserve.
    # Keep every current body-filtered object sample in the collision extent.
    theta = np.arange(64) * (2*np.pi / 64)
    rim = np.column_stack((np.cos(theta), np.sin(theta))) * (max(r.max(),radius) + .002)
    perimeter = (center + rim) @ basis.T
    shell = np.vstack((cluster, perimeter + (low-.002)*axis, perimeter + (high+.002)*axis))
    return shell, axis, dict(native_points=len(points), side_points=int(side.sum()), radius_m=float(radius),
                            thickness_m=float(thickness), observed_arc_deg=float(np.rad2deg(2*np.pi-gaps.max())))


def refine_drawer_cylinder(robot, observed, payload, config):
    cluster = payload["cluster_points"]
    if len(cluster) < 15:
        return payload, None
    fit = fit_cylinder(_visible_surface(observed, cluster), cluster, payload["support_points"],
                       observed.T_world_root[2, :3])
    if fit is None:
        return payload, None
    shell, normal, details = fit
    attachment = robot.points_to_attachment(shell, context=observed, config_path=config)
    return dict(payload, support_points=shell, support_normal=normal, attachment=attachment,
                evidence=dict(payload["evidence"], geometry="current_cylindrical_surface_with_bounded_extent")), details
