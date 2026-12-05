"""Conservative backside support hypotheses from measured camera free space."""
import numpy as np
from scipy.ndimage import binary_dilation


_RING_INNER_PIXELS = 3
_RING_OUTER_PIXELS = 16
_MIN_RING_PIXELS = 50
_RANSAC_SAMPLES = 256
_PLANE_INLIER_TOLERANCE_M = 0.0015
_MIN_INLIER_FRACTION = 0.60
_MIN_TARGET_PLANE_DISTANCE_M = 0.004
_MIN_TARGET_FRONT_OFFSET_M = 0.002
_FREE_SPACE_MARGIN_M = 0.002
_SIDE_PROBE_OFFSET_M = 0.006


def _backproject_mask(image, mask):
    depth = np.asarray(image.depth)
    y, x = np.where(mask & np.isfinite(depth) & (depth > 0))
    if not len(x):
        return np.empty((0, 3), np.float32)
    pixel = np.column_stack((x + image.pixel_center_offset,
                             y + image.pixel_center_offset,
                             np.ones(len(x))))
    rays = pixel @ np.linalg.inv(np.asarray(image.K, dtype=float)).T
    camera_points = rays * (depth[y, x] / rays[:, 2])[:, None]
    transform = np.asarray(image.T_world_camera, dtype=float)
    return (camera_points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def estimate_backing(image, mask):
    """Fit the visible panel around a mask and measure target offset from it."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != np.shape(image.depth):
        raise ValueError('mask must be bool HxW aligned with image.depth')
    depth = np.asarray(image.depth)
    outer = binary_dilation(mask, iterations=_RING_OUTER_PIXELS)
    inner = binary_dilation(mask, iterations=_RING_INNER_PIXELS)
    ring = outer & ~inner & np.isfinite(depth) & (depth > 0)
    y, x = np.where(ring)
    if len(x) < _MIN_RING_PIXELS:
        return None, dict(ring_pixels=len(x), reason='too_few_ring_pixels')

    pixel = np.column_stack((x + image.pixel_center_offset,
                             y + image.pixel_center_offset,
                             np.ones(len(x))))
    rays = pixel @ np.linalg.inv(np.asarray(image.K, dtype=float)).T
    camera_points = rays * (depth[y, x] / rays[:, 2])[:, None]
    transform = np.asarray(image.T_world_camera, dtype=float)
    world = camera_points @ transform[:3, :3].T + transform[:3, 3]

    rng = np.random.default_rng(117)
    best = np.zeros(len(world), bool)
    for ids in rng.integers(0, len(world), (_RANSAC_SAMPLES, 3)):
        a, b, c = world[ids]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal /= norm
        inliers = np.abs((world-a) @ normal) < _PLANE_INLIER_TOLERANCE_M
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < _MIN_RING_PIXELS:
        return None, dict(ring_pixels=len(x), plane_inliers=int(best.sum()), reason='no_dominant_plane')

    points = world[best]
    center = points.mean(axis=0)
    _, _, basis = np.linalg.svd(points-center, full_matrices=False)
    normal = basis[-1]
    if np.dot(transform[:3, 3]-center, normal) < 0:
        normal = -normal
    residual = (points-center) @ normal
    target = _backproject_mask(image, mask)
    signed = (target-center) @ normal
    diagnostic = dict(
        ring_pixels=len(x),
        plane_inliers=int(best.sum()),
        plane_normal_world=normal.tolist(),
        plane_residual_mm={str(q): float(np.percentile(np.abs(residual), q)*1000)
                           for q in (50, 90, 95)},
        target_points=len(target),
        target_in_front=int((signed > _MIN_TARGET_FRONT_OFFSET_M).sum()),
        target_plane_distance_mm={str(q): float(np.percentile(signed, q)*1000)
                                  for q in (5, 25, 50, 75, 95)} if len(signed) else {},
    )
    return (center, normal, target, signed), diagnostic


def backing_plane(image, mask):
    """Return a camera-facing backing plane at any world orientation.

    The observed target must protrude toward the camera from this plane.
    Its normal defines local height; it is independent of world gravity.
    """
    fit, diagnostic = estimate_backing(image, mask)
    if fit is None:
        return None, diagnostic
    center, normal, _, signed = fit
    fraction = diagnostic['plane_inliers'] / diagnostic['ring_pixels']
    median_distance = float(np.median(signed)) if len(signed) else 0.0
    if fraction < _MIN_INLIER_FRACTION or median_distance < _MIN_TARGET_PLANE_DISTANCE_M:
        return None, dict(diagnostic, rejected=True, inlier_fraction=fraction,
                          median_target_plane_distance_m=median_distance)
    plane = np.r_[normal, -center @ normal].astype(np.float32)
    return plane, dict(diagnostic, plane_world=plane.copy(), inlier_fraction=fraction,
                       median_target_plane_distance_m=median_distance)


def ray_margin(image, world_points):
    """Measured depth minus projected point depth; positive values are free space."""
    transform = np.asarray(image.T_world_camera)
    intrinsic = np.asarray(image.K)
    depth = np.asarray(image.depth)
    camera_points = (np.asarray(world_points)-transform[:3, 3]) @ transform[:3, :3]
    margin = np.full(len(camera_points), np.nan, dtype=np.float32)
    in_front = camera_points[:, 2] > 0
    indices = np.flatnonzero(in_front)
    if not len(indices):
        return margin
    uvw = camera_points[indices] @ intrinsic.T
    pixels = np.floor(uvw[:, :2] / camera_points[indices, 2:3]).astype(np.int64)
    valid = ((pixels[:, 0] >= 0) & (pixels[:, 0] < depth.shape[1]) &
             (pixels[:, 1] >= 0) & (pixels[:, 1] < depth.shape[0]))
    indices, pixels = indices[valid], pixels[valid]
    measured = depth[pixels[:, 1], pixels[:, 0]]
    known = np.isfinite(measured) & (measured > 0)
    margin[indices[known]] = measured[known] - camera_points[indices[known], 2]
    return margin


def supported_sides(columns, image, mask, depth_limit, section_sides):
    """Keep only synthesized side contacts whose outward probe is observed free."""
    proxy, normals = section_sides(columns, image, mask, depth_limit)
    if not len(proxy):
        return proxy, normals, dict(proposed=0, kept=0)
    own = ray_margin(image, proxy)
    exterior = ray_margin(image, proxy + normals*_SIDE_PROBE_OFFSET_M)
    keep = (np.isfinite(own) & (own <= 0.001) & np.isfinite(exterior) &
            (exterior >= _FREE_SPACE_MARGIN_M))
    return proxy[keep], normals[keep], dict(
        proposed=len(proxy), kept=int(keep.sum()),
        own_ray_rejected=int((~np.isfinite(own) | (own > 0.001)).sum()),
        exterior_rejected=int((~np.isfinite(exterior) | (exterior < _FREE_SPACE_MARGIN_M)).sum()),
    )
