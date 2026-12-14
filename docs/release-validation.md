# Release validation

Run these commands from the repository root. Use fresh output paths under
`runs/`. See [reproduction](../evaluation/README.md) for the comparison protocol.

## CPU checks

Use a Git checkout on Linux with Python 3.11. The following checks require
no GPU, model downloads or API key. The tests use a local HTTP fixture.

```bash
python3.11 -m venv runs/validation/cpu
source runs/validation/cpu/bin/activate
unset PYTHONPATH LD_LIBRARY_PATH
python -m pip install -c support/config/runtime-constraints.txt -e . 'pytest>=8,<9' 'jinja2>=3.1,<4' 'numpy>=1.26,<2'
python -m pip check
python tools/installation/bootstrap_sources.py --only vamp --check
PYTHONPATH="$PWD/libraries/robot_interface/src:$PWD/libraries/runtime/src" python -m pytest -q tests
deactivate
```

These tests cover official pack compatibility and checksums, planner input
handling, a local provider relay, graph selection and offline handoff checks.

## FR3 planning checks

Use the [offline learning or full installation](installation.md#2-install-the-software) with `roboeden-main` active.
Use Bash for brace expansion. The C++ reference tests need a compiler and
Eigen. The optional SM 8.9 checks require a matching GPU. The two reverse
planning suites also define cases for a separate Panda publication, so the
FR3 selection excludes that parameter.

```bash
python tools/installation/bootstrap_sources.py --only sam3 graspgenx vamp dinov2 --check
ROBOEDEN_RUN_NATIVE_TESTS=1 python -m pytest -q --import-mode=importlib \
  libraries/robot/tests/test_{batch_track_scheduling,build,drawer_fast_path,jacobian_replay,native_runtime,pose_step}.py \
  libraries/robot/tests/test_native_support.py::test_exact_baseline_patch_idempotence_and_unknown_rejection \
  libraries/robot/tests/test_native_support.py::test_native_capt_masks_against_scalar_and_brute_force \
  libraries/robot/tests/test_native_support.py::test_native_capt_batch_updates_against_rebuild_and_brute_force \
  libraries/grasping/tests/test_{contact_policy,geometry_accel,grasp_fast,screening,sphere_cloud,support}.py \
  libraries/pointcloud/tests stages/skill_learning/seed/action_tools/tests -k 'not libero_panda'
```

Check the reported kernel availability for the host architecture. The GPU
suite compares accelerated and reference paths, including FR3 drawer queries,
trajectory scheduling, view selection, gripper geometry and collision masks.

## System integration

Use the main environment to test the simulator, recording and local model interface. See [stage services](#stage-services) for isolated reconstruction and [full distribution checks](#full-distribution-checks) for packaging and onboarding.

```bash
python -m pytest -q support/tests
ROBOEDEN_NATIVE_TESTS=1 ROBOEDEN_CUDA_RECORDING_TESTS=1 ROBOEDEN_TEST_SIM=1 \
  python -m pytest -q libraries/runtime/tests/test_recording_steps_native.py \
  stages/scene_replication/reconstruction/functions/scene_assets/tests/test_bundle_physics_sapien.py
python -m roboeden.sim_smoke --output runs/local/verification/bridge.json
python tests/mock_responses_smoke.py
```

The simulator check uses a synthetic scene and measures motion, camera
output and reset. The transport test uses the installed Codex app-server
and a loopback Responses fixture. It verifies a local pack, image and tool
delivery without a paid inference request. It does not evaluate a real policy.
Use the [quickstart](../README.md#quickstart) for a bounded live planning run.

Record the Git revision, hardware and driver versions, installed profiles,
weight verification, selected tests, skips and failures alongside each run.
Full campaign reproduction, real hardware and third-party distribution rights
require separate review. See [notices](../NOTICES.md).

## Stage services

Start from the [offline learning installation](installation.md#2-install-the-software).
Keep `roboeden-main` active and use the same `ROBOEDEN_ENV_ROOT` as during installation.
Check the capture and reconstruction protocols in dedicated runs.

```bash
export ROBOEDEN_ENV_ROOT="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}"
python support/functions/manage_mcps.py check --stage capture --run runs/install/capture
RUN="$PWD/runs/reconstruction/install-check"
DEPLOY="$(realpath "${ROBOEDEN_BLENDER_DEPLOYMENT:-$ROBOEDEN_ENV_ROOT/../blender/deployment.json}")"
python support/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/support/functions/manage_mcps.py" check --stage reconstruction --run "$RUN" --blender-deployment "$DEPLOY"
```

Check for `protocol_ok: true` for each service. Discovery leaves recording stopped.
Live capture requires a user systemd manager. For a manual profile, use
`manage_mcps.py config` for the selected run. For example, with the variables above:

```bash
python support/functions/manage_mcps.py config --stage reconstruction --run "$RUN" \
  --sam3d-python "$ROBOEDEN_ENV_ROOT/roboeden-sam3d/bin/python" \
  --blender-python "$ROBOEDEN_ENV_ROOT/roboeden-blender/bin/python" \
  --blender-deployment "$DEPLOY"
```

Keep these profiles local to the run. The [launcher](../support/functions/launch_stage.py)
isolates the worker, tools and editor from the host's original scene. See
[trust and persistence](architecture.md#trust-and-persistence).

## Reconstruction and conversion

Run the [CuACD check](#reconstruction-cuacd-collision-generation) and the
[Blender editing test](../support/mcps/blender/README.md#actual-acceptance).
Then use the [blue cube fixture](../stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png)
for an isolated SAM3D run with a fresh home, local DINOv2 source and networking disabled.

```bash
export ROOT="$PWD"
mkdir -p "$ROOT/runs/capture/install-check"
export REVIEWED_OBJECT_IMAGE="$ROOT/runs/capture/install-check/blue_cube.png"
cp stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png "$REVIEWED_OBJECT_IMAGE"
export SAM3D_PREFIX="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/roboeden-sam3d"
export BLENDER_DEPLOY="$(realpath "${ROBOEDEN_BLENDER_DEPLOYMENT:-$ROBOEDEN_ENV_ROOT/../blender/deployment.json}")"
export RUN="$ROOT/runs/reconstruction/new-install-sam3d"
python tools/installation/bootstrap_sources.py --only dinov2 --check
python support/functions/launch_stage.py --run "$RUN" --input "$REVIEWED_OBJECT_IMAGE" \
  --environment "$SAM3D_PREFIX" --blender-deployment "$BLENDER_DEPLOY" reconstruction -- \
  env SCENE_ASSETS_SAM3D_PYTHON="$SAM3D_PREFIX/bin/python" \
  python "$ROOT/stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_sam3d.py" \
  --image "$REVIEWED_OBJECT_IMAGE" --prompt 'blue cube' \
  --source-frame 'Bundled synthetic segmentation fixture blue_cube.png' --output "$RUN/smoke"
```

Check that the selected object is the blue cube on the left. If the worker
reports multiple instances, review them before continuing. Run the
[conversion test](../support/mcps/asset_conversion/README.md#validation) separately.

## Full distribution checks

Use the `all` profile for the complete inventory and native toolchain.
Check the selected robot in [robot.toml](../robot.toml). Keep the published
FR3 models intact and use the [synthetic robot test](../support/mcps/robot_spheres/README.md#validation-records)
to verify onboarding. These checks also require the
[planning runtime verification](installation.md#4-configure-and-verify).

```bash
python tools/installation/bootstrap_sources.py --check
python tools/installation/doctor.py --output runs/install/doctor.json
python support/functions/manage_mcps.py check --stage support --run runs/install/support
python tools/installation/verify_wheels.py --output runs/install/wheels
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests libraries/runtime/tests \
  libraries/robot_interface/tests libraries/inference_runtime/tests stages/scene_replication/observation/functions/tests \
  stages/scene_replication/reconstruction/functions/scene_assets/tests \
  stages/scene_replication/reconstruction/skills/rgbd_scene_assets/tests --import-mode=importlib -q
ROBOEDEN_TEST_SAM3=1 python -m pytest stages/scene_replication/reconstruction/libraries/segmentation/tests -q
```

Use `doctor.py --help` for custom environment and deployment paths.
Record what passed, failed or remains untested. A clean-install result
requires new environments. Keep skill development and deployment snapshots
local to the run. Validate real hardware separately.

## Reconstruction CuACD collision generation

The main profile installs CuACD 0.1.0. For separate package setup, see
[collision generation](../stages/scene_replication/reconstruction/functions/scene_assets/docs/collision-generation.md#installation-and-acceptance).
Check GPU generation and PhysX cooking with the synthetic fixtures in a fresh directory.

```bash
python stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_collision.py \
  --output runs/install/cuacd-smoke-new
```

For production reconstruction acceptance, repeat the same smoke in its isolated launcher
without `--network`, with the actual Blender deployment found during inventory:

```bash
RUN="$PWD/runs/reconstruction/install-cuacd-new"
DEPLOY="$(realpath "${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/../blender/deployment.json")"
python support/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_collision.py" \
  --output "$RUN/cuacd-smoke"
```

Check both `smoke.json` files for successful cooking of the box and annulus
and preservation of the bore. Keep the default backend and report allocation failures.
See [collision generation](../stages/scene_replication/reconstruction/functions/scene_assets/docs/collision-generation.md)
for coordinates, output receipts, CLI/MCP usage and runtime file-limit handling.
