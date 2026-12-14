# VAMP source used by RoboEden

This directory is distributed directly through Git; no separate clone or `pip install vamp` is required. The FR3 model loads the precompiled module in `runtime/resources/robots/fr3_real/native/`.

Upstream is [KavrakiLab/vamp](https://github.com/KavrakiLab/vamp/tree/27cb9b66ebd8d101ce88d330f3b028398afc1cfa), pinned to commit `27cb9b66ebd8d101ce88d330f3b028398afc1cfa`. Original licenses remain in `LICENSE.txt` and `licenses/`. Original/current per-file hashes are in [ROBOEDEN_SOURCE.json](ROBOEDEN_SOURCE.json).

Local changes cover build targets, Python bindings, SIMD queries and batched CAPT updates. The native RoboEden build selects its robot kernels from `runtime/resources/robots/`. The optional standalone VAMP build uses the bundled example headers.

For explicit builds, use the entry points in the [Robot development guide](../../libraries/robot/docs/development.md), this directory's headers, and separately restored nigh, pdqsort, SIMDxorshift, cddlib, and Eigen. See the [installation guide](../../../docs/installation.md) for the complete ordinary installation procedure.
