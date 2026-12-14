"""CPU spatial cleanup with stable original-point indices; never changes coordinates."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OutlierOptions:
    voxel_size_m: float = .005
    cluster_link_radius_m: float = .015
    min_separation_m: float = .05
    max_isolated_voxels: int = 20
    max_isolated_fraction: float | None = .02
    anchor_mode: str = 'largest'
    neighbor_radius_m: float | None = None
    min_neighbors: int = 2
    remove_clusters: bool = True

    def __post_init__(self):
        for name in ('voxel_size_m', 'cluster_link_radius_m', 'min_separation_m', 'neighbor_radius_m'):
            v = getattr(self, name)
            if name == 'neighbor_radius_m' and v is None: continue
            if isinstance(v, (bool, np.bool_)) or not np.isscalar(v) or not np.isfinite(v) or (v < 0 if name == 'min_separation_m' else v <= 0):
                raise ValueError(f'{name} must be a finite metre value in its positive range')
        for name in ('max_isolated_voxels', 'min_neighbors'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        f = self.max_isolated_fraction
        if f is not None and (isinstance(f, bool) or not np.isscalar(f) or not np.isfinite(f) or not 0 <= f <= 1):
            raise ValueError('max_isolated_fraction must be None or in [0,1]')
        if self.anchor_mode not in ('largest', 'seed') or type(self.remove_clusters) is not bool:
            raise ValueError('Invalid anchor_mode or remove_clusters')


@dataclass(frozen=True)
class PointFilterResult:
    keep_indices: np.ndarray
    labels: np.ndarray
    counts: dict
    reason: str


def filter_outliers(points, *, options=None, anchor_indices=None):
    """Remove only far AND small clusters, then optionally sparse voxels.

    Counts use occupied voxels, not duplicated input points. labels maps every
    original point to a cluster. Ambiguous/missing anchor leaves clustering
    unchanged; the separately requested density pass still applies.
    """
    options = OutlierOptions() if options is None else options
    if not isinstance(options, OutlierOptions): raise TypeError('options must be OutlierOptions')
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('points must be finite (N,3) metre coordinates')
    seeds = np.asarray([] if anchor_indices is None else anchor_indices)
    if seeds.size and (seeds.ndim != 1 or seeds.dtype.kind not in 'iu' or np.any(seeds < 0) or np.any(seeds >= len(p))):
        raise ValueError('anchor_indices must index original points')
    if not len(p): return PointFilterResult(np.empty(0, int), np.empty(0, int), {'input': 0, 'kept': 0, 'voxels': 0}, 'empty_input')
    from scipy.spatial import cKDTree
    grid = np.floor(p / options.voxel_size_m)
    if np.max(np.abs(grid)) > 2**52: raise ValueError('coordinates exceed voxel indexing precision')
    keys, inverse = np.unique(grid.astype(np.int64), axis=0, return_inverse=True)
    centers = (keys + .5) * options.voxel_size_m
    tree = cKDTree(centers)
    labels = np.full(len(keys), -1, int)
    sizes = []
    for start in range(len(keys)):
        if labels[start] != -1: continue
        label = len(sizes); labels[start] = label; queue = [start]
        for index in queue:
            for other in tree.query_ball_point(centers[index], options.cluster_link_radius_m):
                if labels[other] == -1:
                    labels[other] = label; queue.append(other)
        sizes.append(len(queue))
    sizes = np.asarray(sizes); keep = np.ones(len(keys), bool); reason = 'ok'
    anchor = None
    if options.remove_clusters:
        if options.anchor_mode == 'largest':
            winners = np.flatnonzero(sizes == sizes.max())
            if len(winners) == 1: anchor = winners[0]
            else: reason = 'ambiguous_anchor'
        else:
            selected = np.unique(labels[inverse[seeds.astype(int)]])
            if len(selected) == 1: anchor = selected[0]
            else: reason = 'anchor_unavailable' if not len(selected) else 'ambiguous_anchor'
        if anchor is not None:
            anchor_tree = cKDTree(centers[labels == anchor])
            for label, size in enumerate(sizes):
                if label == anchor or size > options.max_isolated_voxels: continue
                if options.max_isolated_fraction is not None and size / len(keys) > options.max_isolated_fraction: continue
                members = labels == label
                if anchor_tree.query(centers[members])[0].min() > options.min_separation_m:
                    keep[members] = False
    if options.neighbor_radius_m is not None and keep.any():
        active = np.flatnonzero(keep)
        counts = cKDTree(centers[active]).query_ball_point(centers[active], options.neighbor_radius_m, return_length=True) - 1
        keep[active[counts < options.min_neighbors]] = False
    indices = np.flatnonzero(keep[inverse])
    return PointFilterResult(indices, labels[inverse], {'input': len(p), 'kept': len(indices), 'voxels': len(keys), 'clusters': len(sizes), 'removed_voxels': int((~keep).sum())}, reason)
