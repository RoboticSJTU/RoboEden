"""Local visible support estimation from an aligned RGB-D observation."""

from dataclasses import dataclass, fields
import math

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SupportOptions:
    search_radius_m: float
    exclusion_margin_m: float
    distance_tolerance_m: float
    max_tilt_deg: float
    min_points: int
    min_sectors: int
    max_samples: int
    hypothesis_count: int

    @classmethod
    def read(cls, values):
        if not isinstance(values, dict) or set(values) != {f.name for f in fields(cls)}:
            raise ValueError("grasping_support requires exactly the documented fields")
        result = cls(**values)
        for name in ("min_points", "min_sectors", "max_samples", "hypothesis_count"):
            if type(values[name]) is not int or values[name] < 1:
                raise ValueError(f"grasping_support.{name} must be a positive integer")
        for name in ("search_radius_m", "exclusion_margin_m", "distance_tolerance_m", "max_tilt_deg"):
            value = values[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"grasping_support.{name} must be finite and positive")
        if (
            not result.exclusion_margin_m < result.search_radius_m
            or not result.max_tilt_deg < 90
            or not 3 <= result.min_points <= result.max_samples
            or not 1 <= result.min_sectors <= 8
        ):
            raise ValueError("Invalid grasping_support search, tilt, point budget or sector limits")
        return result


def local_background(background, target, options):
    """Select a narrow horizontal ring around the observed object footprint."""
    if not len(target) or not len(background):
        return np.empty((0, 3), np.float32)
    low = target[:, :2].min(0) - options.search_radius_m
    high = target[:, :2].max(0) + options.search_radius_m
    bottom_limit = np.quantile(target[:, 2], 0.05) + options.distance_tolerance_m
    keep = ((background[:, :2] >= low) & (background[:, :2] <= high)).all(1)
    keep &= background[:, 2] <= bottom_limit
    points = background[keep]
    # Each row is independent. The result order remains the original mask order.
    workers = 6 if len(points) >= 16384 else 1
    distance = cKDTree(target[:, :2]).query(points[:, :2], workers=workers)[0]
    return points[(distance >= options.exclusion_margin_m) & (distance <= options.search_radius_m)]


def _supported(target, normals, offsets, threshold):
    """Test the linear second percentile without sorting decisive columns.

    If both order statistics used for interpolation are on the same side of
    the threshold, a count suffices. Recompute the reference statistic for
    ties across the threshold, rounding boundaries and nonfinite inputs.
    """
    n = len(target)
    if n < 1024 or len(normals) < 4:
        return np.quantile(target @ normals.T + offsets, 0.02, axis=0) >= threshold
    lower = int(np.floor(0.02 * (n - 1)))
    counts = np.zeros(len(normals), dtype=np.int64)
    uncertain = np.zeros(len(normals), dtype=bool)
    # Bound the working set while retaining all rows, including duplicates.
    for i in range(0, n, 1024):
        values = target[i : i + 1024] @ normals.T
        values += offsets
        counts += np.count_nonzero(values < threshold, axis=0)
        uncertain |= ~np.isfinite(values).all(axis=0)
    keep = counts <= lower
    uncertain |= counts == lower + 1
    if uncertain.any():
        values = target @ normals.T + offsets
        keep[uncertain] = np.quantile(values[:, uncertain], 0.02, axis=0) >= threshold
    return keep


def estimate_support(points, target, options):
    """Fit a locally supported upward plane, never inventing an unseen bottom.

    Hypotheses are evaluated together. Spatial sectors reject a small unrelated
    surface on only one side. Maximum consensus selects the visible local support;
    it is a geometric proxy, not an estimate of hidden contacts or material mass.
    """
    diagnostic = dict(
        source="observed_local_rgbd",
        candidate_points=len(points),
        status="insufficient_support",
        inliers=0,
        sectors=0,
    )
    if len(points) < options.min_points or len(target) < 6:
        return None, diagnostic
    if len(points) > options.max_samples:
        points = points[np.linspace(0, len(points) - 1, options.max_samples).astype(int)]
    points = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(0)
    triples = rng.integers(0, len(points), (options.hypothesis_count, 3))
    sampled = points[triples]
    normals = np.cross(sampled[:, 1] - sampled[:, 0], sampled[:, 2] - sampled[:, 0])
    length = np.linalg.norm(normals, axis=1)
    normals = normals[length > 1e-10] / length[length > 1e-10, None]
    normals *= np.where(normals[:, 2:] < 0, -1, 1)
    anchors = sampled[length > 1e-10, 0]
    keep = normals[:, 2] >= np.cos(np.deg2rad(options.max_tilt_deg))
    normals, anchors = normals[keep], anchors[keep]
    if not len(normals):
        return None, diagnostic
    offsets = -np.einsum("ij,ij->i", normals, anchors)
    # A supporting surface cannot cut through a substantial observed object part.
    keep = _supported(np.asarray(target), normals, offsets, -options.distance_tolerance_m)
    normals, offsets = normals[keep], offsets[keep]
    if not len(normals):
        return None, diagnostic
    inliers = np.abs(points @ normals.T + offsets) <= options.distance_tolerance_m
    center = np.median(target[:, :2], axis=0)
    relative = points[:, :2] - center
    sectors = np.floor((np.arctan2(relative[:, 1], relative[:, 0]) + np.pi) * 4 / np.pi).astype(int) % 8
    coverage = np.stack([inliers[sectors == i].sum(0) >= 3 for i in range(8)]).sum(0)
    counts = inliers.sum(0)
    valid = (counts >= options.min_points) & (coverage >= options.min_sectors)
    if not valid.any():
        return None, diagnostic
    index = np.argmax(np.where(valid, counts, -1))
    fitted = points[inliers[:, index]]
    normal = normals[index]
    for _ in range(2):
        centroid = fitted.mean(0)
        normal = np.linalg.svd(fitted - centroid, full_matrices=False)[2][-1]
        normal *= 1 if normal[2] >= 0 else -1
        # Refine within the selected consensus, not a different majority plane.
        offset = -float(np.median(fitted @ normal))
        selected = np.abs(points @ normal + offset) <= options.distance_tolerance_m
        fitted = points[selected]
    coverage = int(sum(np.count_nonzero(sectors[selected] == i) >= 3 for i in range(8)))
    if (
        normal[2] < np.cos(np.deg2rad(options.max_tilt_deg))
        or len(fitted) < options.min_points
        or coverage < options.min_sectors
        or np.quantile(np.asarray(target) @ normal + offset, 0.02) < -options.distance_tolerance_m
    ):
        return None, diagnostic
    plane = np.r_[normal, offset].astype(np.float32)
    height = float(-(normal[:2] @ center + offset) / normal[2])
    diagnostic.update(
        status="estimated",
        plane_world=plane.copy(),
        inliers=len(fitted),
        sectors=coverage,
        bottom_height_at_target_center_m=height,
        median_residual_m=float(np.median(np.abs(fitted @ normal + offset))),
    )
    return plane, diagnostic
