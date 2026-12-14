# Optional robot-generation toolchain

Ordinary use of the built-in FR3 does not need this toolchain. Prefer the Git-distributed precompiled modules described in the [installation guide](../../../docs/installation.md).

Install the separate native environment only when adding a robot or explicitly regenerating sphere models:

```bash
conda env create -f runtime/third_party/robot_spheres/environment.yml
# After returning to the Python 3.11 environment with RoboEden packages installed:
export NATIVE_PREFIX="$(conda run -n cricket python -c 'import sys; print(sys.prefix)' | tail -n 1)"
bash runtime/third_party/robot_spheres/scripts/build.sh
```

`sources.json` pins Foam, Cricket, and dependency sources. `fetch_dependencies.py` reuses existing sources, fills missing dependencies, and applies build patches without downloading over distributed VAMP. `scripts/build.sh` builds generation tools and the Coal reference mesh tool; it does not generate or overwrite robot models.

To rebuild only an existing robot's Python bindings, do not install Foam/Cricket. Use `fetch_dependencies.py --motion-only` to restore nigh, pdqsort, SIMDxorshift, and cddlib, and supply Eigen and a C++17 compiler. See the [Robot development guide](../../libraries/robot/docs/development.md).

See [robot-spheres MCP](../../../roboeden/services/mcps/robot_spheres/README.md) for new-model generation. Source URDFs, models, validated headers, and published rebuild snapshots belong in `runtime/resources/robots/`; temporary experiment outputs are not substitutes.
