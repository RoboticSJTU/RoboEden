# API Reference

Applicable version: `roboeden-pointcloud 0.1.2`. The public namespace is `roboeden_pointcloud`. Public geometry interfaces are `RGBDImage`, `VoxelGrid`, `VoxelDelta`, `get_voxel_radius`, `voxelize`, `masked_pointclouds`, `voxel_difference`, `to_pointcloud`, `visualize_voxels`, and `visualize_pointcloud`; CPU filtering interfaces are linked at the end.

## 1. General Conventions

- Lengths are in meters. `T_world_camera` transforms camera coordinates to a shared world frame; camera axes are X right, Y down, Z forward. All image extrinsics must refer to the same world frame.
- Inputs are aligned, undistorted pinhole RGB-D. Depth is optical-axis Z, not Euclidean distance to the optical center. No depth estimation, registration, or distortion correction is performed.
- Images may be NumPy arrays or PyTorch Tensors; noncontiguous input is allowed. Computation uses `cuda:0`; CPU inputs transfer to GPU and GPU inputs move to that device. Inputs are not modified; no autograd graph is built.
- `H,W` are individual image dimensions; views may differ in size. `N` is the occupied-voxel count. Geometry and color accumulation use CUDA float64; voxel indices/counts use int64 and RGB uses uint8. Output planning clouds use CPU float32.
- Each valid depth pixel is an equally weighted sample, without pixel subsampling. NaN, Inf, zero, and negative depths are ignored; black pixels are valid colors.
- The unit grid uses a fixed `origin`, with indices `floor((p-origin)/voxel_size)`; negative coordinates round down. All views in a call share one grid, without per-view cropping or re-centering.
- Radius means cube circumsphere radius: `voxel_size = 2*voxel_radius/sqrt(3)`. In ideal geometry the sphere covers observed points in the voxel; float32 conversion introduces rounding. This coverage is not proof of continuous collision safety or physical safety.

## 2. `RGBDImage`

```text
RGBDImage(rgb, depth, K, T_world_camera, pixel_center_offset=0.5)
```

| Parameter | Type / shape | Default | Contract |
|---|---|---|---|
| `rgb` | uint8 `(H,W,3)` | Required | RGB order, range 0–255; BGR, RGBA, and floating-point colors are not accepted |
| `depth` | floating-point `(H,W)` | Required | RGB-aligned optical-axis Z depth in meters; H/W must be positive |
| `K` | `(3,3)` | Required | Finite invertible intrinsics, positive focal lengths, final row `[0,0,1]`; skew supported |
| `T_world_camera` | `(4,4)` | Required | Finite rigid transform, orthogonal rotation with determinant 1 |
| `pixel_center_offset` | float | `0.5` | `[0,1]`; back-project using `(x+offset,y+offset)`; select for input calibration, typically `0.0` for integer-pixel-center calibration |

This frozen dataclass retains input references; `voxelize` performs validation. It neither copies input nor loads files. Fields cannot be reassigned, but arrays/Tensors remain mutable: do not modify them concurrently during computation. The caller decodes disk images to arrays and converts millimeter depth to meters first.

## 3. `voxelize`

```text
voxelize(images, *, voxel_radius=None, origin=(0.0, 0.0, 0.0),
         config_path=None) -> VoxelGrid
```

| Parameter | Type / shape | Default | Contract |
|---|---|---|---|
| `images` | Iterable[RGBDImage] | Required | View collection; empty, single-view, and multi-view collections supported |
| `voxel_radius` | float / None | None | Positive finite circumsphere radius in meters; None reads shared configuration |
| `origin` | `(3,)` | `(0,0,0)` | Grid origin in world coordinates, not the current cloud's minimum corner |
| `config_path` | str / Path / None | None | External shared TOML; None uses package resources; an explicit radius bypasses configuration |

**Pipeline:** generate valid pixel coordinates on GPU → back-project using `K⁻¹` → apply extrinsics → merge views → grid indexing → exact integer encoding and one-dimensional `torch.unique` deduplication/counting → integer decoding → `index_add_` color accumulation. Encoding uses mixed radix over current axis ranges, preserves lexicographic order, and neither hashes nor truncates. Six range scalars transfer to CPU for a Python-integer product-overflow check. Ranges that cannot fit int64 use exact three-column GPU unique. All dense geometry and voxel reductions execute on CUDA, without per-point Python calls. Image order does not change weights, but duplicate input images increase their sample weight.

**Returns:** `VoxelGrid`, with rows in lexicographic voxel-index order. RGB is the per-channel arithmetic mean using PyTorch round-to-nearest-even. Empty collections or entirely invalid depth return an empty CUDA grid without CPU fallback.

**Errors:** Non-`RGBDImage` elements raise `TypeError`; invalid calibration, image shapes/types, radius, origin, or unsupported coordinate-index ranges raise `ValueError`. `abs((p-origin)/size) >= 2**52` is rejected to avoid grid-index precision loss. Missing CUDA raises `RuntimeError`; underlying Tensor conversion, CUDA OOM, file, and TOML parsing errors propagate unchanged.

For one image, `masked_pointclouds(image, mask, *, voxel_radius)` returns two uncolored world-frame float32 center arrays: full scene and target. The second set includes each cell hit by any valid-depth pixel in the aligned Boolean mask. It uses the same zero-origin grid, voxel ordering and depth conventions as two independent voxelizations, but projects depth only once and does not compute colors.

## 4. `VoxelGrid`

Obtain through `voxelize`, not direct construction. Data belongs to that call and does not read later configuration updates; callers should treat it as a read-only snapshot.

| Field / property | Type / shape | Meaning |
|---|---|---|
| `indices` | CUDA int64 `(N,3)` | Occupied-voxel indices |
| `colors` | CUDA uint8 `(N,3)` | Mean RGB, row-aligned with indices |
| `counts` | CUDA int64 `(N,)` | Valid pixel count per voxel |
| `origin` | CUDA float64 `(3,)` | World-frame grid origin |
| `voxel_radius` | float | Radius snapshot for this call, in meters |
| `voxel_size` | float | Cube side length in meters |
| `centers` | CUDA float64 `(N,3)` | Centers computed from indices and origin; creates a result on each access |
| `device` | str | `"cuda:0"` |
| `len(voxels)` | int | Occupied-voxel count |

An empty grid has `(0,3)` two-dimensional fields and `(0,)` counts. Frozen prevents field reassignment, not mutation of internal Tensor contents. Objects consume process-local GPU memory; released references follow the PyTorch caching allocator's lifecycle. Cross-process sharing and concurrent in-place writes are unsupported.

`grid.clone() -> VoxelGrid` copies all GPU fields and the origin, returning an independent snapshot.

`grid.select(rows) -> VoxelGrid` accepts a one-dimensional Boolean mask of length N or strictly increasing, unique integer row indices in `[0,N)`; CPU/GPU inputs are supported. It returns a CUDA subset preserving row correspondence between keys, RGB, and counts, with unchanged origin/resolution and independently owned fields. Empty integer indices return an empty grid. Invalid shape/type or duplicate/out-of-range/unordered indices raise ValueError. Use self-filtering's `return_indices=True` output to preserve stable voxel identities.

## 4.1 `voxel_difference`

```text
voxel_difference(previous, current) -> VoxelDelta
```

Both arguments are read-only `VoxelGrid` objects with exactly matching world origins and voxel_radius. Their indices must be CUDA:0 int64 `(N,3)`, unique and lexicographically increasing. Identity is the integer triplet, not a floating-point center, RGB, or pixel count. Mismatched origins/resolutions raise ValueError; no automatic requantization occurs.

Returns frozen `VoxelDelta`, with four CUDA int64 index arrays: `removed` points to previous rows absent from current; `added` points to current rows absent from previous; `retained_previous` and `retained_current` pair identical keys row by row, ordered by previous row number. Removed/added row numbers are ascending; empty results have shape `(0,)`. `algorithm` is `packed_int64_searchsorted`, `lexicographic_gpu_sort`, or `empty`, identifying the exact algorithm used.

Ordinary ranges use shared collision-free integer encoding and batched GPU binary search. Encoding overflow triggers stable GPU sorting along all three axes and matching adjacent equal rows. Complete key or XYZ arrays are not downloaded to CPU; only six integer range scalars synchronize. Outputs stay on CUDA; callers timing GPU completion must synchronize the device. Inputs are not modified. Returned Tensors remain mutable and should be treated as read-only results.

Incorrect object types raise TypeError. Invalid index device/type/shape, ordering/uniqueness, or mismatched grid metadata raises ValueError. CUDA absence and device faults propagate. The caller must ensure both grids belong to the same registered world frame and decide whether missing cells should be deleted. This function compares supplied occupancy sets; it does not infer occlusion, unknown space, or free space.

## 5. `to_pointcloud`

```text
to_pointcloud(voxels, *, T_target_world=None) -> numpy.ndarray
```

| Parameter | Type / shape | Default | Contract |
|---|---|---|---|
| `voxels` | VoxelGrid | Required | Output of `voxelize` |
| `T_target_world` | `(4,4)` / None | None | Rigid transform from world to target frame; None retains world coordinates |

**Returns:** An independently owned, writable, C-contiguous CPU float32 `(N,3)` array, without colors, radii, or counts, preserving voxel row order. Empty grids return `(0,3)`. Center computation and coordinate transforms run on GPU; return completes device synchronization and host copying. Rotated voxels remain covered by spheres of the same radius.

**Errors:** Incorrect object types raise `TypeError`; nonrigid transforms or centers not representable as finite float32 raise `ValueError`. CUDA absence and underlying device errors propagate unchanged.

For VAMP, target coordinates must use the selected model's root frame. The array carries no collision radius; VAMP independently reads `motion_planning.point_radius_m = 0.002` by default, not `voxels.voxel_radius`. Keep explicit point_radius consistent across filtering and planning within one stage. Robot and attachment filtering based on the observed state is still required before IK/planning.

Motion-planning input order is voxel → `to_pointcloud` → motion planning's `filter_self_from_pointcloud`. Reuse the filtered result for all motion solves within one stage; do not re-filter for candidate joint states. See the [README](../README.md#stage-point-clouds-for-motion-planning) for stage boundaries and reuse rules.

## 6. Visualization

```text
visualize_voxels(voxels) -> plotly.graph_objects.Figure
visualize_pointcloud(points, *, point_size=2.0) -> plotly.graph_objects.Figure
```

| Parameter | Type / shape | Default | Contract |
|---|---|---|---|
| `voxels` | VoxelGrid | Required | Display actual-size colored cubes in world coordinates |
| `points` | NumPy / Tensor `(N,3)` | Required | Finite XYZ; RGB columns not accepted; CPU/GPU Tensors and empty arrays allowed |
| `point_size` | float | `2.0` | Positive finite display size in pixels, unrelated to VAMP's metric point radius |

Each voxel is a `Mesh3d` cell with 8 vertices and 12 triangles; geometry arrays are constructed on CUDA then transferred to CPU. Point clouds use uniformly blue `Scatter3d` without per-point color. Both Figures use metric axes and true aspect ratios with browser WebGL rotation and zoom. Point markers show center distributions, not collision-sphere volumes.

Functions neither launch a browser nor write files or automatically subsample. Call `.show()` to display or `.write_html(path, include_plotlyjs=True)` for offline HTML; Plotly handles directories and overwrites. Output size grows with voxel/point count; GPU, host memory, and browser resources constrain large data.

**Errors:** Invalid voxel object types raise `TypeError`; invalid point shape, nonfinite values, or display size raise `ValueError`. Visualization backend, GPU, file-write, and browser errors follow the relevant libraries' behavior.

## 7. `get_voxel_radius`

```text
get_voxel_radius(config_path=None) -> float
```

`config_path` is str/Path or None; the default reads packaged `package_config.toml`. Requires `schema_version = 1` and a positive finite numeric `pointcloud.voxel_radius_m`, excluding booleans. Current default: 0.005 m. Specified configuration is not merged with defaults. Missing fields, invalid radius, or invalid schema raise `ValueError`; file and TOML parsing errors propagate. No CUDA required; configuration is reread on each call.

See the [README](../README.md#complete-example) for a complete executable example and [Shared Configuration](development.md#shared-configuration) for configuration and motion-planning integration.

## CPU Point-Cloud Cleanup and Geometry

See the [Filtering and Geometry API](filters.md), including OutlierOptions, filter_outliers, fit_support_plane, and describe_points.
