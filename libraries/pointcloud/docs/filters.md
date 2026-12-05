# Point-Cloud Filtering and Geometry Primitives

These interfaces run on CPU without starting CUDA. Input and output use the same caller-specified metric coordinate frame; object identities are not inferred.

```python
import numpy as np
from roboeden_pointcloud import OutlierOptions, filter_outliers, fit_support_plane
points = np.array([[0., 0., 0.], [.01, 0., 0.], [1., 0., 0.]])
options = OutlierOptions(max_isolated_fraction=.4)
result = filter_outliers(points, options=options)
clean = points[result.keep_indices]
assert result.keep_indices.tolist() == [0, 1]
plane = fit_support_plane(np.array([[0.,0.,.8], [.1,0.,.8], [0.,.1,.8]]))
assert len(plane.inlier_indices) == 3
```

`filter_outliers(points, *, options=None, anchor_indices=None)` accepts a finite `(N,3)` array. Empty input returns an empty result; invalid values/shapes raise `ValueError`. It neither modifies points in place nor moves them. `keep_indices` follows original input order; `labels` assigns clusters to all input points; `counts` records input/retained point and voxel counts; `reason` is `ok`, `empty_input`, `ambiguous_anchor`, or `anchor_unavailable`.

`OutlierOptions`:

| Parameter | Default | Meaning |
|---|---:|---|
| `voxel_size_m` | .005 | Positive statistics-grid side length; not voxel_radius |
| `cluster_link_radius_m` | .015 | Positive connectivity distance between voxel centers |
| `min_separation_m` | .05 | Nonnegative minimum center distance from the anchor cluster |
| `max_isolated_voxels` | 20 | Maximum occupied-voxel count of a removable cluster |
| `max_isolated_fraction` | .02 | Maximum fraction of the original candidate's total voxels; None disables this condition |
| `anchor_mode` | `largest` | Largest cluster; or `seed` to specify the anchor using original point indices |
| `remove_clusters` | True | Whether to run distant-small-cluster filtering |
| `neighbor_radius_m` | None | Optional density-check radius; None disables it |
| `min_neighbors` | 2 | Minimum number of other occupied voxels within the radius, excluding itself |

A cluster is removed only when its distance is strictly greater than the threshold, its count is within the limit, and its fraction is within the limit. A tie for largest cluster or seeds hitting multiple clusters prevents distant-cluster deletion; seeds hitting none return `anchor_unavailable`. Separately enabled density filtering runs only once. The algorithm queries spatial trees per cluster instead of building an all-pairs point-distance matrix; large dense connected clusters can still be expensive.

Cluster statistics are not semantic judgments. Thin handles, sparse distant targets, and disconnected occluded fragments require suitable parameters; do not rely on largest when background dominates. Filtering target points does not authorize deleting environment obstacles.

`fit_support_plane(points, *, gravity_axis=(0,0,1), distance_tolerance=.003)` returns a `PlaneFit` with its normal along the given axis, not arbitrary-plane RANSAC. `plane` is unit-normal `(nx,ny,nz,d)`; `inlier_indices` references original points; `residuals` has length N, with NaN for invalid points. Fewer than three valid inliers returns None. Height refinement and inliers stay synchronized; returned inliers satisfy the supplied distance tolerance.

`describe_points(points)` returns `count`, median `center`, and `(2,3)` `bounds`. For an empty cloud, center/bounds are None. Inputs must be finite.
