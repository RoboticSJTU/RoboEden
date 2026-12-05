"""Estimate an upright circular rim from calibrated depth points in its image box."""

import numpy as np
from scipy.optimize import least_squares


def _fit_band(xy, rng):
    # Triplets provide initial circles even when the back of the opening is occluded.
    triples = rng.integers(len(xy), size=(192, 3))
    a, b, c = xy[triples].transpose(1, 0, 2)
    u, v = b - a, c - a
    determinant = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
    usable = np.abs(determinant) > 1e-6
    if not usable.any():
        return None
    u, v, a = u[usable], v[usable], a[usable]
    u2, v2 = np.sum(u*u, axis=1), np.sum(v*v, axis=1)
    offset = np.column_stack((u2*v[:, 1] - v2*u[:, 1], u[:, 0]*v2 - v[:, 0]*u2))
    centers = a + offset / (2 * determinant[usable, None])
    radii = np.linalg.norm(centers - a, axis=1)
    best = None
    score = 0
    for center, radius in zip(centers, radii):
        if not .009 <= radius <= .20:
            continue
        residual = np.abs(np.linalg.norm(xy - center, axis=1) - radius)
        tolerance = min(.003, .09 * radius)
        keep = residual < tolerance
        count = np.count_nonzero(keep)
        if count > score:
            score = count
            best = center, radius, keep
    if best is None or score < max(9, .52 * len(xy)):
        return None
    center, radius, keep = best
    inliers = xy[keep]
    def errors(params):
        return np.linalg.norm(inliers - params[:2], axis=1) - params[2]
    fit = least_squares(errors, [*center, radius], loss="soft_l1", f_scale=.001)
    center, radius = fit.x[:2], float(fit.x[2])
    dist = np.linalg.norm(xy - center, axis=1)
    keep = np.abs(dist - radius) < min(.003, .09 * radius)
    offsets = xy[keep] - center
    angles = np.sort(np.arctan2(offsets[:, 1], offsets[:, 0]))
    if len(angles) < 9:
        return None
    gaps = np.diff(np.r_[angles, angles[0] + 2*np.pi])
    span = float(np.degrees(2*np.pi - gaps.max()))
    bins = len(np.unique(np.floor((angles + np.pi) * 12 / (2*np.pi))))
    if span < 115 or bins < 5 or np.mean(dist < radius * .75) > .12:
        return None
    return center, radius, keep, span


def estimate_rim(points, up):
    """Return (center_root, radius_m, diagnostics) or raise ValueError on weak support.

    The radius follows the observed lip surface. It is not a certified inner
    clearance. Input points must correspond to a current box around the rim.
    """
    points, up = np.asarray(points, dtype=float), np.asarray(up, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or up.shape != (3,):
        raise ValueError("Expected Nx3 rim points and a 3-vector up direction")
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid up direction")
    up = up / norm
    points = points[np.isfinite(points).all(axis=1)]
    # Give the near side and far side comparable sampling density across cameras.
    _, rows = np.unique(np.floor(points / .0015), axis=0, return_index=True)
    points = points[rows]
    if len(points) < 9:
        raise ValueError("Too few observed rim points")
    e1 = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
    e1 /= np.linalg.norm(e1)
    axes = np.column_stack([e1, np.cross(up, e1)])
    heights = points @ up
    rng = np.random.default_rng(41)
    # Discard isolated high outliers by trying successively lower upper slices.
    for height in np.quantile(heights, [1., .985, .96, .90, .80]):
        idx = np.flatnonzero((heights >= height - .004) & (heights <= height + .0015))
        if len(idx) < 9:
            continue
        if len(idx) > 1024:
            idx = rng.choice(idx, 1024, replace=False)
        fit = _fit_band(points[idx] @ axes, rng)
        if fit is None:
            continue
        center, radius, keep, span = fit
        rim_height = float(np.quantile(heights[idx[keep]], .85))
        return axes @ center + up * rim_height, radius, {
            "method": "horizontal_rim_circle", "observed_voxels": len(points),
            "band_samples": len(idx), "inliers": int(keep.sum()),
            "angular_span_deg": span, "radius_m": radius,
            "rim_height_m": rim_height,
        }
    raise ValueError("Insufficient circular rim support; obtain a clearer view of the opening")
