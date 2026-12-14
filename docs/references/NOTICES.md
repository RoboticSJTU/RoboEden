# Third-party notices

RoboEden's original code is available under the [MIT License](../../LICENSE).
The paper, datasets, model weights and third-party components retain
their respective terms.

## Bundled components

| Component | Source and notices |
|---|---|
| VAMP and local changes | [License](../../runtime/third_party/vamp/LICENSE.txt), [source records](../../runtime/third_party/vamp/ROBOEDEN_SOURCE.json), [dependency licenses](../../runtime/third_party/vamp/licenses/) and [patch license](../../runtime/libraries/robot/src/roboeden_robot/motion_planning/native/patches/LICENSE.txt) |
| FR3 and native bindings | [Robot provenance](../../runtime/resources/robots/fr3_real/provenance.json), [Franka description license](../../runtime/resources/robots/fr3_real/licenses/franka_description_LICENSE), [model configuration](../../runtime/resources/robots/fr3_real/robot_config.json) and [build dependencies](../../runtime/third_party/robot_spheres/sources.json) |
| Convex polytope conversion | The FR3 VAMP extension includes [cddlib](https://github.com/cddlib/cddlib/tree/87220b4001ff88bb408bee0ab69cd19806abd9e9), distributed under [GPL version 2 or later](https://github.com/cddlib/cddlib/blob/87220b4001ff88bb408bee0ab69cd19806abd9e9/COPYING). See the [build recipe](../../runtime/libraries/robot/src/roboeden_robot/motion_planning/native/CMakeLists.txt) and [source revisions](../../runtime/third_party/robot_spheres/sources.json). |
| Drawer planning | The original notices are embedded in [nanoflann](../../runtime/resources/robots/fr3_real/drawer_native/nanoflann.hpp) and [pdqsort](../../runtime/resources/robots/fr3_real/drawer_native/pdqsort.h). |
| Scanned objects | [Tabletop sources and changes](../../roboeden/simulation/scenes/ts001/README.md), [conversion notice](../../roboeden/simulation/scenes/ts001/LICENSE_CONVERSION.txt), [mouse scan and changes](../../roboeden/simulation/assets/objects/white_wireless_mouse_scan_derived/README.md) and [mouse license](../../roboeden/simulation/assets/objects/white_wireless_mouse_scan_derived/LICENSE.txt) |

## Separately obtained components

The installer uses [pinned upstream repositories](../../runtime/third_party/sources.json)
and [runtime dependencies](../../roboeden/services/config/install.toml). Obtain access to the
models under their respective terms. [Planning model records](../../runtime/resources/models/provenance.json)
and [reconstruction records](../../roboeden/services/config/reconstruction-models.json) identify
expected files and hashes. Access to this repository grants no rights to those
weights, provider accounts or hosted services.

The supported deployment is simulation. Native binaries are platform specific.
Hardware operation requires independent integration and validation.
