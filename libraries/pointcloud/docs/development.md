# Architecture and Development Guide

Applicable version: `roboeden-pointcloud 0.1.3`. See the [README](../README.md) for usage and the [API Reference](api.md) for parameters and data contracts.

## Components

| File | Responsibility |
|---|---|
| [core.py](../src/roboeden_pointcloud/core.py) | RGB-D input, CUDA calibration and back-projection, voxel indexing, color reduction, planning point-cloud conversion |
| [config.py](../src/roboeden_pointcloud/config.py) | Uncached radius reads from shared TOML without device initialization |
| [visualization.py](../src/roboeden_pointcloud/visualization.py) | CUDA cube-mesh data and interactive Plotly/WebGL Figures |

The package provides neither an MCP service nor a persistent scene. Native PyTorch GPU operators perform matrix operations, indexing, sorting/deduplication, and color accumulation; this package composes them into RGB-D back-projection and voxel fusion. [Motion planning](../../robot/README.md) provides VAMP collision checking and kinematics.

## GPU and Memory

`torch` and `plotly` are imported lazily. The first fusion/voxel conversion initializes CUDA; a missing GPU raises an error rather than falling back to CPU. NumPy inputs are copied to the device; CUDA Tensor inputs do not pass through host memory. Geometry and color reductions use float64; result colors are compressed to uint8.

Persistent callers may explicitly call `voxelize([])` during service preparation to initialize CUDA outside the first planning request. Actual image-fusion operators still require separate warmup and timing. Package import does not perform this step; performance records should preserve both first-call and synchronized warm-state measurements.

Each `voxelize` merges all valid pixels in that call, performs one GPU one-dimensional unique operation using exact mixed-radix int64 encoding, then decodes integers to lexicographically ordered 3D indices. A range product exceeding int64 uses three-column GPU unique. Encoding is shared with voxel_difference in [keys.py](../src/roboeden_pointcloud/keys.py); only six integer range scalars transfer to CPU, without coordinate truncation or hashing. Temporary storage grows with valid pixel count and occupied voxel count. Float64 throughput, sorting, host transfers, and initial device startup affect runtime; small inputs are not guaranteed to be faster. Returning CPU clouds or visualization arrays synchronizes CUDA; performance comparisons must use the same synchronization boundaries.

The package does not cache environments or merge observations across calls. Callers maintain grid alignment by reusing the same origin, radius, and world frame. Later calls do not modify existing grids. Tensors are mutable; avoid concurrent writes to the same object across threads.

`VoxelGrid.select` / `clone` preserve GPU data and integer identities. [difference.py](../src/roboeden_pointcloud/difference.py) computes occupancy set differences and row mappings in CUDA batches, using searchsorted for ordinary ranges and stable three-axis GPU sorting for extreme index ranges. Memory is O(N+M); neither complete outputs nor key tables are downloaded to CPU. Callers explicitly own snapshots; no global map is introduced. Historical validation records are archived and are not evidence that the current version passes.

## Shared Configuration

The sole source configuration is [libraries/config.toml](../../config.toml); this package's `package_config.toml` is a relative symbolic link. setuptools packages the link target's contents as wheel/sdist resources; installed packages do not depend on repository paths or the current working directory.

`pointcloud.voxel_radius_m` controls this package's default voxel circumsphere radius. Motion planning independently reads `motion_planning.point_radius_m` as the VAMP point radius and base self-filter expansion (2 mm by default); interpolation still uses `motion_planning.interpolation.resolution`.

- Editable install: modify the shared source configuration; the next call reads the new value.
- Wheel: uses the configuration snapshot captured at build time. Pass centralized runtime configuration explicitly through both packages' `config_path` interfaces.
- Explicit `voxel_radius` or `point_radius` overrides its respective configuration. `VoxelGrid` stores the radius used at generation; it does not determine VAMP's point-sphere radius.
- Radius configuration does not modify existing voxels, robot spheres, or attachment spheres; VAMP environments are constructed per call.

## Installation and Validation

Python `>=3.11`, NumPy `>=1.24,<3`, CUDA-enabled PyTorch `==2.7.1` with an available NVIDIA GPU, and Plotly `>=5.18,<7`. Visualization requires browser WebGL; generating Figures/HTML does not require a desktop window. Builds use setuptools `>=68` and compile no native extension.

Run from the repository root:

```bash
python -m pip install -e "libraries/pointcloud[test]" -e libraries/robot
env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B -m pytest -q -p no:cacheprovider \
  libraries/robot/tests
```

The legacy motion-planning tests in `test_pointcloud_config.py` require a separate Panda publication. Standalone point-cloud tests use synthetic RGB-D without models, a simulator, or external images. Coverage includes multiple views, skew, negative coordinates, color reduction, empty observations, invalid calibration, GPU-only execution, target-frame transforms, configuration reloading, and HTML structure. [Radius integration tests](../../robot/tests/test_pointcloud_config.py) verify that actual VAMP collision boundaries change with shared configuration.

After building a wheel, validate imports, configuration resources, CUDA fusion, and motion-planning integration in isolation. Write validation results to the designated output directory for the current round; remove build directories, one-off rendering outputs, and test caches before delivery.
