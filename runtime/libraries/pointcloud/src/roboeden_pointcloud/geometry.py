"""Small geometry operations preserving input point correspondence."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PlaneFit:
    plane: np.ndarray
    inlier_indices: np.ndarray
    residuals: np.ndarray


def fit_support_plane(points, *, gravity_axis=(0, 0, 1), distance_tolerance=.003):
    """Densest slab normal to gravity_axis; None when fewer than three finite points.

    Plane is unit (nx,ny,nz,d), n dot x + d = 0. Residuals correspond
    to all input rows (invalid rows have NaN). No point positions are modified.
    """
    p = np.asarray(points, float); normal = np.asarray(gravity_axis, float)
    if p.ndim != 2 or p.shape[1] != 3: raise ValueError('points must be (N,3)')
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0: raise ValueError('gravity_axis must be nonzero finite (3,)')
    if isinstance(distance_tolerance, bool) or not np.isfinite(distance_tolerance) or distance_tolerance <= 0: raise ValueError('distance_tolerance must be positive')
    normal = normal / np.linalg.norm(normal)
    ids = np.flatnonzero(np.isfinite(p).all(axis=1))
    if len(ids) < 3: return None
    heights = p[ids] @ normal; order = np.argsort(heights, kind='stable'); z = heights[order]
    ends = np.searchsorted(z, z + 2 * distance_tolerance, side='right')
    start = int(np.argmax(ends - np.arange(len(z))))
    selected = ids[order[start:ends[start]]]
    while len(selected) >= 3:
        height = np.median(p[selected] @ normal)
        retained = selected[np.abs(p[selected] @ normal - height) <= distance_tolerance]
        if len(retained) == len(selected):
            residuals = np.full(len(p), np.nan); residuals[ids] = p[ids] @ normal - height
            return PlaneFit(np.r_[normal, -height], retained, residuals)
        selected = retained
    return None


def describe_points(points):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all(): raise ValueError('points must be finite (N,3)')
    return {'count': len(p), 'center': np.median(p, axis=0) if len(p) else None,
            'bounds': np.array([p.min(axis=0), p.max(axis=0)]) if len(p) else None}
