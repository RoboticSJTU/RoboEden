# RoboEden Pointcloud

Build colored sparse voxels from multiple aligned RGB-D views, output uncolored point clouds for motion planning, and provide interactive 3D rotation and zoom.

| Item | Value |
|---|---|
| Distribution / import name | `roboeden-pointcloud` / `roboeden_pointcloud` |
| Applicable version | `0.1.3` |
| Python | `>=3.11` |
| Compute backend | PyTorch `2.7.1`, `cuda:0`; requires an available CUDA GPU |
| Visualization | Plotly `>=5.18,<7`, browser WebGL |

## Interfaces

| Interface | Purpose |
|---|---|
| `RGBDImage` | Single-view RGB, metric depth, intrinsics, extrinsics, and pixel-center offset |
| `voxelize` | CUDA back-projection, multi-view fusion, voxel deduplication, and color averaging; returns `VoxelGrid` |
| `masked_pointclouds` | Full and target-only uncolored voxel centers from one calibrated projection and one occupancy reduction |
| `to_pointcloud` | One center point per occupied voxel, optionally transformed to the robot root frame; returns CPU float32 `(N,3)` |
| `VoxelGrid.select` / `clone` | Preserve integer identities on CUDA while creating an ordered filtered subset / independent snapshot |
| `voxel_difference` | CUDA integer-voxel set difference with row mappings for removed, added, and retained cells |
| `visualize_voxels` | Colored cube Mesh3d Figure |
| `visualize_pointcloud` | Single-color Scatter3d Figure |
| `get_voxel_radius` | Read the voxel circumsphere radius |

The voxel radius is the center-to-corner distance, **0.005 m** by default. Cube side length is `2 × radius / sqrt(3)`, approximately **5.77 mm**. Voxel color is the arithmetic mean RGB of all valid observed pixels in that voxel; the point cloud contains XYZ only. Voxels record occupancy observed in depth images; they do not infer occupancy in occluded regions or object interiors.

See the [API Reference](docs/api.md) for detailed contracts and the [Development Guide](docs/development.md) for configuration, GPU implementation, dependencies, and tests.

## Installation

Run in the RoboEden CUDA environment from the repository root:

```bash
source roboeden/tools/installation/activate.sh
python -m pip install -e runtime/libraries/pointcloud
```

Add `--no-deps --no-build-isolation` if dependencies are already installed. CUDA-enabled PyTorch and a compatible NVIDIA driver are required; CPU-only PyTorch cannot perform voxel fusion. Package import and configuration reads do not initialize CUDA. The motion-planning package depends on this package; install both from source with `python -m pip install -e runtime/libraries/pointcloud -e runtime/libraries/robot`.

## Complete Example

This example uses two self-contained synthetic RGB-D images without reading or writing files. Run from the repository root in the CUDA environment above:

```python
import numpy as np
from roboeden_pointcloud import (
    RGBDImage, voxelize, to_pointcloud, visualize_voxels, visualize_pointcloud,
)

h, w = 32, 32
y, x = np.indices((h, w))
rgb = np.stack([x * 8, y * 8, np.full_like(x, 128)], axis=-1).astype(np.uint8)
depth = np.ones((h, w), dtype=np.float32)  # Optical-axis Z depth in meters.
K = np.array([[160., 0., w / 2], [0., 160., h / 2], [0., 0., 1.]])
T1 = np.eye(4)
T1[0, 3] = 2.0
T2 = T1.copy()
T2[0, 3] += 0.02
images = [RGBDImage(rgb, depth, K, T1), RGBDImage(rgb, depth, K, T2)]

voxels = voxelize(images)  # Read the radius from runtime/libraries/config.toml.
points = to_pointcloud(voxels)  # Uncolored, contiguous CPU float32 (N,3).
voxel_figure = visualize_voxels(voxels)
pointcloud_figure = visualize_pointcloud(points)
print(voxels.device, len(voxels), points.shape, voxels.voxel_radius)
# On a desktop or in a notebook, call voxel_figure.show() / pointcloud_figure.show().
# Offline export: voxel_figure.write_html("voxels.html", include_plotlyjs=True).
```

## Voxel and Collision Radius Configuration

Shared configuration: [runtime/libraries/config.toml](../config.toml).

```toml
schema_version = 1

[pointcloud]
voxel_radius_m = 0.005

[motion_planning]
point_radius_m = 0.002

[motion_planning.interpolation]
resolution = 32
```

Without an explicit radius, `voxelize` reads `pointcloud.voxel_radius_m`. VAMP's `point_radius=None` independently reads `motion_planning.point_radius_m`; self-filtering uses the same collision-point sphere radius plus the robot's global compensation. Configuration is read on every call without a persistent cache.

An explicit `voxel_radius` affects only the grid; an explicit `point_radius` affects only collision checking and filtering. They represent voxel resolution and collision geometry, respectively, and need not match. Point-cloud filtering and planning within one stage must use the same fixed `point_radius`. A 2 mm point sphere does not necessarily cover a voxel with a 5 mm circumsphere radius and is not proof of full occupied-volume coverage. Supply external shared configuration through both packages' `config_path` parameters; an existing VoxelGrid retains its resolution snapshot.

Point-cloud coordinates must match the robot model's root frame. If extrinsics produce world coordinates, use `to_pointcloud(voxels, T_target_world=T_root_world)`. Motion planning's `filter_self_from_pointcloud` must still be called before IK or planning. See the [motion planning API](../robot/docs/api.md) for the full contract.

## Stage Point Clouds for Motion Planning

For motion planning, use this order:

1. Generate colored voxels from calibrated RGB-D.
2. Call `to_pointcloud` to convert voxels into an uncolored PCD in the model root frame. Here PCD means a CPU float32 `(N,3)` point-cloud array.
3. Call `robot.motion_planning.filter_self_from_pointcloud` with the **complete measured joint state at observation capture**; if holding an object, also provide the attachment at that time. Keep the point-sphere radius consistent with subsequent collision checking and planning, independently of voxel radius.
4. Save the filtered PCD. **Reuse this same PCD for `ik`, `ik_track`, `validate`, and `plan_trajectory` within one stage**, with the same point radius, coordinate frame, and attachment definition.

Within one stage, do not re-filter for candidate IK states, planning endpoints, or future robot states, and do not separately generate or crop different environment clouds for different interfaces. VAMP updates the moving robot and attachment with the query state; this is not implemented by repeatedly removing points from the PCD.

The caller owns the stage point cloud; this package introduces no implicit global cache. After a new environment observation, environment geometry change, frame change, or attachment-definition change, repeat conversion and filtering to establish the next stage point cloud.

To maintain a collision environment incrementally across observations, fix the world-grid origin, voxel resolution, and root transform. Use `grid.select(keep_indices)` to preserve voxel identities after self/held-object filtering, then use the robot's [`prepare_voxel_context` / `update_voxel_context`](../robot/docs/contexts.md). Differences compare integer `(ix,iy,iz)` keys; changes in color or pixel count do not change collision points. Only added voxel centers are converted and transferred; deletion uses existing CAPT IDs.

CPU target outlier cleanup and support geometry: [Filtering and Geometry API](docs/filters.md).
