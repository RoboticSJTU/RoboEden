"""Estimate a held ring center from current cylindrical sidewall depth."""
import numpy as np
from scipy.spatial import cKDTree


def held_rim_center(snapshot, payload):
    observed = payload["cluster_points"]
    if len(observed) < 8:
        return None
    up = payload["support_normal"]
    up = up / np.linalg.norm(up)
    x = np.eye(3)[np.argmin(np.abs(up))]
    x -= up * (x @ up)
    x /= np.linalg.norm(x)
    axes = np.column_stack((x, np.cross(up, x)))
    extent = payload["support_points"] @ axes
    diameter = np.max(np.ptp(extent, axis=0))
    tree = cKDTree(observed)
    wall = []
    for frame in snapshot.images.values():
        camera = np.linalg.inv(snapshot.T_world_root) @ frame.T_world_camera
        obs_cam = (observed - camera[:3, 3]) @ camera[:3, :3]
        visible = obs_cam[obs_cam[:, 2] > .01]
        if not len(visible):
            continue
        projected = visible @ frame.K.T
        uv = projected[:, :2] / projected[:, 2:]
        lo = np.maximum(np.floor(uv.min(axis=0) - 8).astype(int), 0)
        hi = np.minimum(np.ceil(uv.max(axis=0) + 9).astype(int), frame.depth.shape[::-1])
        if np.any(hi - lo < 5):
            continue
        u, v = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        z = frame.depth[v, u]
        rays = np.stack((u + frame.pixel_center_offset, v + frame.pixel_center_offset,
                         np.ones_like(u)), axis=-1) @ np.linalg.inv(frame.K).T
        p = (rays * z[:, :, None]) @ camera[:3, :3].T + camera[:3, 3]
        du = p[1:-1, 2:] - p[1:-1, :-2]
        dv = p[2:, 1:-1] - p[:-2, 1:-1]
        normals = np.cross(du, dv)
        norm = np.linalg.norm(normals, axis=-1)
        # Exclude depth discontinuities before estimating a local sidewall tangent.
        valid = ((norm > 1e-12) & (np.abs(normals @ up) < .3 * norm)
                 & (np.linalg.norm(du, axis=-1) < .006)
                 & (np.linalg.norm(dv, axis=-1) < .006))
        points = p[1:-1, 1:-1][valid]
        if len(points):
            wall.extend(points[tree.query(points)[0] < .005] @ axes)
    if len(wall) < 12:
        return None
    points = np.unique(np.round(np.asarray(wall) / .0005).astype(int), axis=0) * .0005
    if len(points) < 8:
        return None
    # Three sidewall samples determine a circle. Score measured support across
    # the arc, excluding the bore and straight gripper sides by diameter.
    groups = np.random.default_rng(0).integers(len(points), size=(256, 3))
    best = None
    for a, b, c in points[groups]:
        m = np.stack((b - a, c - a))
        if abs(np.linalg.det(m)) < 1e-5:
            continue
        center = a + np.linalg.solve(2*m, (m*m).sum(axis=1))
        radius = np.linalg.norm(a - center)
        if not .36 * diameter < radius < .60 * diameter:
            continue
        residual = abs(np.linalg.norm(points - center, axis=1) - radius)
        inliers = residual < .0008
        score = inliers.sum()
        if score >= 8 and (best is None or score > best[0]):
            best = score, points[inliers]
    if best is None:
        return None
    points = best[1]
    origin = np.mean(points, axis=0)
    offsets = points - origin
    coeffs = np.linalg.lstsq(np.column_stack((2*offsets, np.ones(len(points)))),
                             (offsets*offsets).sum(axis=1), rcond=None)[0]
    center = origin + coeffs[:2]
    return axes @ center + up * np.median(observed @ up)
