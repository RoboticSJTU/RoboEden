# Dependencies and distribution boundaries

The complete software inventory is maintained in [install.toml](../support/config/install.toml); [installation.md](installation.md) governs installation and acceptance testing.

- Git retains maintained source, required tests, the published robot/native hash closure, selected reconstructed scenes, isolated source-world assets, and licenses.
- Restore weights in `resources/models` from pinned sources and hashes; weights are not committed. Restore downloaded third-party sources through [sources.json](../third_party/sources.json). Modified VAMP source is distributed directly and must not be overwritten by upstream.
- Write ignored runtime data to `runs/`. Environments, download/build caches, and backups must not become implicit runtime dependencies.
- The three formal stages do not mount `simulation_human`; information passes only through public observations, recordings, and reconstructed deliveries.
- The current FR3 and explicit legacy Panda resources do not depend on the LIBERO benchmark. RGB-only/VGGT, Depth-Anything, and historical experiments are no longer part of the maintained chain.
- Every local Python package can build its own wheel. Wheel installation does not include NVIDIA drivers, licensed models, published native robot resources, or real-robot drivers.
