# Third-party sources

Pinned sources are listed in [sources.json](sources.json). Restore/check them with `python roboeden/services/functions/bootstrap_sources.py [--check]`. Do not overwrite existing checkouts at different versions.

| Source | Purpose |
|---|---|
| sam3 | Segmentation in the main environment |
| GraspGenX + repository patches | Fallback grasp network |
| sam-3d-objects | Independent SAM3D inference; do not install all upstream training/cloud dependencies |
| dinov2 | Pinned local DINO backbone code for isolated SAM3D; checkpoint weights remain in the SAM3D model bundle |
| meshoptimizer | Native mesh-decimation library for reconstructed models |
| [vamp](vamp/README.md) | Modified SIMD planning source distributed through Git; verified with per-file hashes |
| [robot_spheres](robot_spheres/README.md) | Foam/Cricket/Coal and the new-robot generation toolchain, with its own sources.json |

Model weights are not part of source checkouts; see the [installation guide](../../docs/installation.md) for installation and licensing. Retain upstream licenses. RGB-only/VGGT/Depth-Anything and benchmark checkouts have been removed.
