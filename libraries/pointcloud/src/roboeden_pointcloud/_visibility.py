"""Depth, image bounds and sampled line-of-sight checks for camera poses."""

from itertools import islice

import numpy as np
from scipy.spatial import cKDTree

from ._roi import workers

_RADIUS_M = 0.012
_FRACTIONS = np.linspace(0.1, 0.90, 16)
_BATCH_SIZE = 128


def depth_interval(camera, margin):
    """Return the preferred optical-depth interval for view poses, not image filtering."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid observation depth margin")
    bounds = camera.get("depth_range_m")
    if bounds is None:
        return None
    near, far = map(float, bounds)
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        return None
    return (near + margin, far - margin) if near + margin < far - margin else None


def evaluate_view(T_root_camera, points, obstacles, camera, *, depth_margin_m):
    """Return eligibility, reason, distance and estimated usable target fraction."""
    distance = float(np.linalg.norm(points - T_root_camera[:3, 3], axis=1).min())
    screen = ViewScreen(points, obstacles, camera, depth_margin_m)
    why, fraction = next(screen.evaluate([T_root_camera]))
    return why == "eligible", why, distance, fraction


class ViewScreen:
    """Evaluate a fixed target and obstacle cloud for one observation, in input order."""

    def __init__(self, points, obstacles, camera, margin):
        self.points = points
        self.obstacles = obstacles
        self.camera = camera
        self.interval = depth_interval(camera, margin)
        self._tree = None

    def evaluate(self, poses):
        """Yield (reason, coverage) pairs without materializing a pose-by-cloud tensor."""
        it = iter(poses)
        while batch := list(islice(it, _BATCH_SIZE)):
            yield from self._evaluate_batch(batch)

    def _project(self, pose):
        if self.interval is None:
            return "no_usable_depth_interval", None
        near, far = self.interval
        xyz = (self.points - pose[:3, 3]) @ pose[:3, :3]
        inside = np.flatnonzero((xyz[:, 2] >= near) & (xyz[:, 2] <= far))
        if not len(inside):
            return "depth_range", None
        camera = self.camera
        uv = xyz[inside] @ np.asarray(camera["K"]).T
        uv = uv[:, :2] / uv[:, 2, None] / [camera["width"], camera["height"]]
        visible = inside[np.all((uv >= 0) & (uv <= 1), axis=1)]
        if not len(visible):
            return "field_of_view", None
        return "eligible", visible

    def _evaluate_batch(self, poses):
        reasons = []
        coverage = np.zeros(len(poses))
        rows, origins, targets = [], [], []
        for i, pose in enumerate(poses):
            why, visible = self._project(pose)
            reasons.append(why)
            if visible is None:
                continue
            coverage[i] = len(visible) / len(self.points)
            if len(self.obstacles):
                # Preserve the original stride. The number of rays varies by pose.
                rows.append(i)
                origins.append(pose[:3, 3])
                targets.append(self.points[visible[:: max(1, len(visible) // 16)]])

        if rows:
            blocked = self._blocked_fractions(origins, targets)
            coverage[rows] *= 1.0 - blocked
            for row, fraction in zip(rows, blocked, strict=True):
                if fraction == 1.0:
                    reasons[row] = "known_occlusion"
        return zip(reasons, coverage.tolist(), strict=True)

    def _blocked_fractions(self, origins, targets):
        """Query the same 16 samples per ray and reduce variable ray counts by pose."""
        if self._tree is None:
            self._tree = cKDTree(self.obstacles)
        counts = np.array([len(t) for t in targets])
        starts = np.cumsum(counts) - counts
        origins = np.repeat(origins, counts, axis=0)
        offsets = np.concatenate(targets) - origins
        rays = origins + _FRACTIONS[:, None, None] * offsets
        samples = rays.reshape(-1, 3)
        # No neighbor in range yields infinity. The threshold remains strictly exclusive.
        distances, _ = self._tree.query(
            samples, distance_upper_bound=_RADIUS_M, workers=workers(len(samples))
        )
        blocked = (distances.reshape(len(_FRACTIONS), -1) < _RADIUS_M).any(axis=0)
        return np.add.reduceat(blocked, starts) / counts
