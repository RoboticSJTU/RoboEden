# Segmentation Development Guide

Applies to `roboeden-segmentation` 0.2.0.

## Components and Algorithm Boundaries

- [`src/roboeden_segmentation/__init__.py`](../src/roboeden_segmentation/__init__.py): exports inference, encoding reuse, standalone postprocessing, and result types.
- [`api.py`](../src/roboeden_segmentation/api.py): configuration/input checks, process-local lifecycle and mutex, native calls, and result adaptation.
- [`roboeden/stages/scene_replication/reconstruction/libraries/config.toml`](../../config.toml): `[segmentation]` configuration. Source packages read a relative symlink; wheels contain a configuration snapshot.
- [`tests`](../tests): boundary/model lifecycle tests and CUDA consistency checks against an independent upstream processor.

Image encoding, text encoding, geometric hints, and mask decoding all use native SAM 3 implementations.
This package adapts normalized xyxy→cxcywh conversion, single-instance selection or all-candidate output, fixed shapes for no results, per-instance CUDA depth-median distant-point filtering, pixel boxes computed from final masks, and independently owned CPU NumPy outputs.
It does not depend on robot, pointcloud, simulator, or MCP, and performs neither depth projection nor geometric compensation.

## Dependencies and Resources

Python 3.11+, NumPy 1.26.x, Pillow, PyTorch 2.7.1, torchvision 0.22.1, einops, and locally installed `sam3==0.2.0`.
The SAM 3 source commit is pinned in the [source manifest](../../../../../../../runtime/third_party/sources.json); a version number alone does not replace commit pinning.
Upstream SAM 3 dependencies such as timm, ftfy, iopath, and huggingface_hub are managed by its installation metadata.
CUDA inference requires native bfloat16 on fixed device `cuda:0`. The local runtime environment is Python 3.11 / CUDA 12.6 / RTX 4090.
This package has no native extension or additional compilation stage and does not enable `torch.compile`.

Weights are supplied by local path and not distributed in wheels; see [model provenance](../../../../../../../runtime/resources/models/provenance.json) and the [API configuration contract](api.md#initialize).
`load_from_HF=False` prevents weight downloads from Hugging Face during model construction.
The vocabulary uses SAM 3's own packaged resource. Importing has no GPU side effects; only explicit initialization loads the model.

Process-global strong references retain model/processor; one mutex protects both loading and inference.
No model unload, replacement, or cross-process service is provided. Long-lived caller processes avoid repeated loading; process exit releases their model.
Reinitialization with identical configuration (including depth margin) and weight metadata does not reload; changed file metadata rejects replacement.
Create a new process for different weights. Do not `fork` after CUDA initialization; use `spawn` for multiprocessing.
First-execution GPU kernel costs do not imply model reload; initialization does not promise warmup for every image size.

## Installation and Build

Run from the repository root in an environment with CUDA PyTorch:

```bash
python -m pip install -e runtime/third_party/sam3
python -m pip install -e 'roboeden/stages/scene_replication/reconstruction/libraries/segmentation[test]'
python -m pip wheel --no-deps roboeden/stages/scene_replication/reconstruction/libraries/segmentation -w runs/validation/roboeden-segmentation-wheels
```

setuptools discovers packages using the `src` layout; `package_config.toml` is package data.
For wheels, check Python modules and configuration resources, then validate imports and explicit-checkpoint initialization outside the repository.
Successful imports from the source directory are not wheel validation. At other install locations, the base for configuration-relative paths changes; deployment must provide explicit weights or external configuration.

## Tests

Lifecycle/contract tests without real models:

```bash
python -m pytest -q -p no:cacheprovider roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests
```

Real-model tests use an independent RGB fixture and default reconstruction configuration, requiring local weights and available CUDA:

```bash
ROBOEDEN_TEST_SAM3=1 python -m pytest -q -p no:cacheprovider roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests
```

Coverage includes single construction under concurrent repeated initialization, retry after failed initialization, no replacement on settings conflict, serialized thread inference, no prompt-state leakage, mask ownership, threshold override/restoration, no matches, distant leakage/invalid-depth removal, depth-margin override/restoration, and input boundaries.
Real GPU tests use nonsquare RGB and compare text/box predictions with direct native-processor calls while verifying that the real model is constructed only once. The multi-instance fixture concatenates an existing rendered RGB image with its horizontal flip and requires at least two native detections. It is synthetic image input, not a new two-object simulation scene. Checks cover all masks/scores, independent NumPy boxes and depth oracles, single-instance compatibility, empty results, and hints.

Set `ROBOEDEN_SEGMENTATION_EVIDENCE_DIR=<output-directory>` to save `instances.npz` during real-model tests (input RGB, native-matched candidate outputs, test depth, and filtered results) for reports/reproduction. Otherwise tests write no result files. Store evidence in the designated output directory for the current round, separately from the maintained interface contract.

### Isolated Wheel Calls

After building and installing to a temporary directory, use that directory to override the current environment's editable package. Below, `runs/validation/segmentation-site` is the install target for this run; choose another empty directory if it exists. Do not uninstall the current package. Tests and external models still come from the repository, but the tested package must import from the install target:

```bash
python -m pip wheel --no-deps --no-build-isolation roboeden/stages/scene_replication/reconstruction/libraries/segmentation -w runs/validation/segmentation-wheels
python -m pip install --no-deps --no-compile --target runs/validation/segmentation-site \
  runs/validation/segmentation-wheels/roboeden_segmentation-0.2.0-py3-none-any.whl
ROBOEDEN_TEST_SAM3=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -I -c '
import pathlib, sys
site = pathlib.Path("runs/validation/segmentation-site").resolve()
sys.path.insert(0, str(site))
import roboeden_segmentation as package
assert pathlib.Path(package.__file__).is_relative_to(site)
assert "torch" not in sys.modules
import pytest
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests"]))
'
```

Run at the repository root. Real-backend tests explicitly read repository reconstruction configuration, so they do not depend on the wheel install location's default relative checkpoint path. Prepare runtime/test dependencies first in external environments; `--no-deps` is not complete environment installation.

### Report Rebuild

Real-model tests can generate `instances.npz`. The report builder needs `results.json` from the same round, matching source/weight identity, with `evidence.instances_sha256` matching that NPZ. With both inputs, rebuild a report by specifying the evidence directory, without calling models:

```bash
python roboeden/stages/scene_replication/reconstruction/libraries/segmentation/examples/build_report.py --evidence-dir "${CURRENT_ROUND_EVIDENCE_DIRECTORY:?}" --output "${REPORT_PATH:?}"
```

`--evidence-dir` defaults to this package's `validation/` and must contain `results.json` and `instances.npz`. `--output` defaults to `report.html` in that directory. The command only writes the report; it does not modify inputs or run tests.
