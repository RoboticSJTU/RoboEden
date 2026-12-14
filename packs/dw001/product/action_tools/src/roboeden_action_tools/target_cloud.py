"""Conservative target-only completion on an observed, body-filtered voxel cloud."""

from dataclasses import dataclass
from importlib.resources import files
from numbers import Real
from pathlib import Path
import tomllib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._pointcloud import unique_rows as _unique_rows


@dataclass(frozen=True)
class TargetCloudOptions:
    radius_m: float = 0.02
    max_isolated_points: int = 8

    def __post_init__(self):
        if (isinstance(self.radius_m, (bool, np.bool_))
                or not isinstance(self.radius_m, Real)
                or not np.isfinite(self.radius_m) or self.radius_m < 0):
            raise ValueError("radius_m must be a finite nonnegative distance in metres")
        if type(self.max_isolated_points) is not int or self.max_isolated_points < 0:
            raise ValueError("max_isolated_points must be a nonnegative integer")

    @classmethod
    def from_config(cls, config_path=None, *, radius_m=None, max_isolated_points=None):
        """Explicit arguments override shared pointcloud.target_postprocess defaults."""
        source = (Path(config_path) if config_path is not None else
                  files("roboeden_pointcloud").joinpath("package_config.toml"))
        config = tomllib.loads(source.read_text(encoding="utf-8"))
        if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
            raise ValueError("Unsupported packages config schema_version; expected 1")
        settings = dict(config.get("pointcloud", {}).get("target_postprocess", {}))
        if radius_m is not None:
            settings["radius_m"] = radius_m
        if max_isolated_points is not None:
            settings["max_isolated_points"] = max_isolated_points
        return cls(**settings)


@dataclass(frozen=True)
class TargetCloudResult:
    keep_indices: np.ndarray
    added_indices: np.ndarray
    removed_indices: np.ndarray
    diagnostics: dict


def _sparse_components(points, radius):
    """Reference radius graph for small or sparsely occupied point sets."""
    edges = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
                       shape=(len(points), len(points))).tocsr()
    count, labels = connected_components(graph, directed=False)
    return labels, np.bincount(labels, minlength=count)


def _components(points, radius):
    """Exact radius connectivity without materializing dense point-pair graphs.

    Cells with side radius/2 are cliques, not downsampled output geometry. First
    connect their actual representatives, then test every remaining possible
    cross-component cell pair against original points. No approximate neighbor
    search, truncated neighborhood, or target-local crop is used.
    """
    # Match cKDTree's coordinate precision, including float32/integer inputs.
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 128:
        return _sparse_components(points, radius)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = (points - points.min(axis=0)) / (radius / 2)
    # Avoid integer overflow or unreliable cell assignment at extreme scales.
    if not np.isfinite(scaled).all() or scaled.max() > 2**50:
        return _sparse_components(points, radius)
    _, first, inverse, sizes = _unique_rows(
        np.floor(scaled).astype(np.int64), axis=0,
        return_index=True, return_inverse=True, return_counts=True)
    # Direct sparse graphs are cheaper when contraction removes few vertices
    # and no cell has dense occupancy. This affects cost, not connectivity.
    if len(first) * 2 > len(points) and sizes.max() <= 8:
        return _sparse_components(points, radius)

    order = np.argsort(inverse, kind="stable")
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    grouped = points[order]
    spans = (np.maximum.reduceat(grouped, starts, axis=0)
             - np.minimum.reduceat(grouped, starts, axis=0))
    diameter = np.linalg.norm(spans, axis=1).max()
    # Check actual bounds as well as nominal grid width for floating-point safety.
    if diameter >= radius:
        return _sparse_components(points, radius)
    representatives = points[first]
    labels, _ = _sparse_components(representatives, radius)
    parent = np.arange(labels.max() + 1)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    if len(parent) > 1:
        # Each point is within its cell's diameter of its representative. Thus
        # every true radius edge has representative distance <= radius+2*diameter.
        # Expand only this broad phase; the final distance test stays <= radius.
        bound = np.nextafter(radius + 2 * diameter, np.inf)
        pairs = cKDTree(representatives).query_pairs(bound, output_type="ndarray")
        pairs = pairs[labels[pairs[:, 0]] != labels[pairs[:, 1]]]
        trees = {}
        for a, b in pairs:
            ra, rb = root(labels[a]), root(labels[b])
            if ra == rb:
                continue
            if sizes[a] < sizes[b]:
                a, b = b, a
            if a not in trees:
                trees[a] = cKDTree(grouped[starts[a]:starts[a] + sizes[a]])
            if b not in trees:
                trees[b] = cKDTree(grouped[starts[b]:starts[b] + sizes[b]])
            # Count instead of materializing edges. This retains the inclusive
            # squared-distance boundary used by query_pairs, without sqrt rounding.
            if trees[a].count_neighbors(trees[b], radius):
                parent[rb] = ra
    roots = np.array([root(index) for index in range(len(parent))])
    _, point_labels = np.unique(roots[labels][inverse], return_inverse=True)
    return point_labels, np.bincount(point_labels)


def refine_target_cloud(body_cloud, selected_indices, *, options=None, eligible_indices=None):
    """Remove small disconnected mask clusters and recover bounded omitted fragments.

    Input rows are occupied voxel samples, in one metric frame. Exact duplicates
    count once. Both inputs, coordinates, and the environment remain unchanged.
    No ROI crop precedes residual connectivity: a table connected outside the
    radius must not masquerade as a small recoverable fragment. Masks are not
    rewritten and no new points or unobserved surfaces are synthesized.
    """
    options = TargetCloudOptions() if options is None else options
    if not isinstance(options, TargetCloudOptions):
        raise TypeError("options must be TargetCloudOptions")
    cloud = np.asarray(body_cloud)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
        raise ValueError("body_cloud must contain finite (N,3) metre coordinates")
    indices = np.asarray(selected_indices)
    if (indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu")
            or np.any(indices < 0) or np.any(indices >= len(cloud))):
        raise ValueError("selected_indices must index body_cloud rows")
    original = np.zeros(len(cloud), bool)
    original[indices.astype(int)] = True
    eligible = np.ones(len(cloud), bool)
    if eligible_indices is not None:
        eligible_rows = np.asarray(eligible_indices)
        if (eligible_rows.ndim != 1 or (eligible_rows.size and eligible_rows.dtype.kind not in "iu")
                or np.any(eligible_rows < 0) or np.any(eligible_rows >= len(cloud))):
            raise ValueError("eligible_indices must index body_cloud rows")
        eligible[:] = False
        eligible[eligible_rows.astype(int)] = True
    diag = dict(radius_m=float(options.radius_m), max_isolated_points=options.max_isolated_points,
                input_points=int(original.sum()), environment_points=len(cloud),
                added_points=0, removed_points=0, added_clusters=0, removed_clusters=0,
                reason="ok")

    def result(keep):
        added, removed = np.flatnonzero(keep & ~original), np.flatnonzero(original & ~keep)
        diag.update(output_points=int(keep.sum()), added_points=len(added), removed_points=len(removed))
        return TargetCloudResult(np.flatnonzero(keep), added, removed, diag)

    if not original.any():
        diag["reason"] = "empty_target"
        return result(original)
    if options.radius_m == 0 or options.max_isolated_points == 0:
        diag["reason"] = "disabled"
        return result(original)

    # Work on unique coordinates so duplicates cannot consume the cluster budget.
    unique, inverse = _unique_rows(cloud, axis=0, return_inverse=True)
    selected = np.zeros(len(unique), bool)
    selected[inverse[original]] = True
    rows = np.flatnonzero(selected)
    labels, sizes = _components(unique[rows], options.radius_m)
    # Preserve all tied largest clusters rather than choosing an arbitrary identity.
    protected = (sizes == sizes.max()) | (sizes > options.max_isolated_points)
    remove = ~protected[labels]
    keep = selected.copy()
    keep[rows[remove]] = False
    diag.update(mask_clusters=len(sizes), removed_clusters=int((~protected).sum()),
                largest_mask_cluster_points=int(sizes.max()),
                tied_largest_clusters=int((sizes == sizes.max()).sum()))

    # Exclude the ORIGINAL mask, not only the retained part: removed outliers must
    # not be recovered, or serve as bridges to other rejected residual geometry.
    residual = np.flatnonzero(~selected)
    if len(residual):
        labels, sizes = _components(unique[residual], options.radius_m)
        unique_eligible = np.zeros(len(unique), bool)
        unique_eligible[inverse[eligible]] = True
        disallowed = np.zeros(len(sizes), bool)
        np.logical_or.at(disallowed, labels, ~unique_eligible[residual])
        recover = (sizes <= options.max_isolated_points) & ~disallowed
        # Large or ineligible residual components can never be recovered. Keep
        # their global connectivity, but avoid querying their target distances.
        candidates = recover[labels]
        if candidates.any():
            distances = cKDTree(unique[keep]).query(unique[residual[candidates]])[0]
            farthest = np.zeros(len(sizes))
            np.maximum.at(farthest, labels[candidates], distances)
            recover &= farthest <= options.radius_m
        keep[residual[recover[labels]]] = True
        diag.update(residual_clusters=len(sizes), added_clusters=int(recover.sum()))
    return result(keep[inverse])
