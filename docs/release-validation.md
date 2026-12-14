# Release validation

Run these commands from the repository root. Use fresh output paths under
`runs/`. See [reproduction](../roboeden/evaluation/README.md) for the comparison protocol.

## CPU checks

Use a Git checkout on Linux with Python 3.11. The following checks require
no GPU, model downloads or API key. The tests use a local HTTP fixture.

```bash
python3.11 -m venv runs/validation/cpu
source runs/validation/cpu/bin/activate
unset PYTHONPATH LD_LIBRARY_PATH
python -m pip install -c roboeden/services/config/runtime-constraints.txt -e . 'pytest>=8,<9' 'jinja2>=3.1,<4' 'numpy>=1.26,<2'
python -m pip check
python roboeden/tools/installation/bootstrap_sources.py --only vamp --check
PYTHONPATH="$PWD/runtime/libraries/robot_interface/src:$PWD/runtime/libraries/runtime/src" python -m pytest -q roboeden/tools/validation
deactivate
```

These tests cover official pack compatibility and checksums, planner input
handling, a local provider relay, graph selection and offline handoff checks.

## FR3 planning checks

Use the [offline learning or full installation](installation.md#2-install-the-software) with `roboeden-main` active.
Use Bash for brace expansion. The C++ reference tests need a compiler and
Eigen. The optional SM 8.9 checks require a matching GPU.

```bash
python roboeden/tools/installation/bootstrap_sources.py --only sam3 graspgenx vamp dinov2 --check
seed=roboeden/stages/skill_learning/seed
PYTHONPATH="$PWD:$PWD/$seed:$PWD/$seed/library_mcp/tests:$PWD/$seed/library_mcp/src:$PWD/$seed/action_tools/src" \
  ROBOEDEN_RUN_NATIVE_TESTS=1 ROBOEDEN_TEST_GRASPGENX=1 python -m pytest -q --import-mode=importlib \
  runtime/libraries/{robot,grasping,sapien,pointcloud}/tests roboeden/services/mcps/robot_spheres/tests \
  "$seed"/{action_tools,library_mcp,task_planner,video_validation,development_validation}/tests
```

Check the reported kernel availability for the host architecture. The GPU
suite compares accelerated and reference paths, including FR3 drawer queries,
trajectory scheduling, view selection, gripper geometry and collision masks.

## System integration

Use the main environment to test the simulator, recording and local model interface. See [stage services](#stage-services) for isolated reconstruction and [full distribution checks](#full-distribution-checks) for packaging and onboarding.

```bash
python -m pytest -q roboeden/services/tests
ROBOEDEN_NATIVE_TESTS=1 ROBOEDEN_CUDA_RECORDING_TESTS=1 ROBOEDEN_TEST_SIM=1 \
  python -m pytest -q runtime/libraries/runtime/tests/test_recording_steps_native.py \
  roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests/test_bundle_physics_sapien.py
python -m roboeden.cli.sim_smoke --output runs/local/verification/bridge.json
python roboeden/tools/validation/mock_responses_smoke.py
```

The simulator check uses a synthetic scene and measures motion, camera
output and reset. The transport test uses the installed Codex app-server
and a loopback Responses fixture. It verifies a local pack, image and tool
delivery without a paid inference request. It does not evaluate a real policy.
Use the [quickstart](../README.md#quickstart) for a bounded live planning run.

Record the Git revision, hardware and driver versions, installed profiles,
weight verification, selected tests, skips and failures alongside each run.
Full campaign reproduction, real hardware and third-party distribution rights
require separate review. See [notices](references/NOTICES.md).

## Stage services

Start from the [offline learning installation](installation.md#2-install-the-software).
Keep `roboeden-main` active and use the same `ROBOEDEN_ENV_ROOT` as during installation.
Check the capture and reconstruction protocols in dedicated runs.

```bash
export ROBOEDEN_ENV_ROOT="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}"
python roboeden/services/functions/manage_mcps.py check --stage capture --run runs/install/capture
RUN="$PWD/runs/reconstruction/install-check"
DEPLOY="$(realpath "${ROBOEDEN_BLENDER_DEPLOYMENT:-$ROBOEDEN_ENV_ROOT/../blender/deployment.json}")"
python roboeden/services/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/roboeden/services/functions/manage_mcps.py" check --stage reconstruction --run "$RUN" --blender-deployment "$DEPLOY"
```

Check for `protocol_ok: true` for each service. Discovery leaves recording stopped.
Live capture requires a user systemd manager. For a manual profile, use
`manage_mcps.py config` for the selected run. For example, with the variables above:

```bash
python roboeden/services/functions/manage_mcps.py config --stage reconstruction --run "$RUN" \
  --sam3d-python "$ROBOEDEN_ENV_ROOT/roboeden-sam3d/bin/python" \
  --blender-python "$ROBOEDEN_ENV_ROOT/roboeden-blender/bin/python" \
  --blender-deployment "$DEPLOY"
```

Keep these profiles local to the run. The [launcher](../roboeden/services/functions/launch_stage.py)
isolates the worker, tools and editor from the host's original scene. See
[trust and persistence](architecture.md#trust-and-persistence).

## Reconstruction and conversion

Run the [CuACD check](#reconstruction-cuacd-collision-generation) and the
[Blender editing test](../roboeden/services/mcps/blender/README.md#actual-acceptance).
Then use the [blue cube fixture](../roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png)
for an isolated SAM3D run with a fresh home, local DINOv2 source and networking disabled.

```bash
export ROOT="$PWD"
mkdir -p "$ROOT/runs/capture/install-check"
export REVIEWED_OBJECT_IMAGE="$ROOT/runs/capture/install-check/blue_cube.png"
cp roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests/fixtures/blue_cube.png "$REVIEWED_OBJECT_IMAGE"
export SAM3D_PREFIX="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/roboeden-sam3d"
export BLENDER_DEPLOY="$(realpath "${ROBOEDEN_BLENDER_DEPLOYMENT:-$ROBOEDEN_ENV_ROOT/../blender/deployment.json}")"
export RUN="$ROOT/runs/reconstruction/new-install-sam3d"
python roboeden/tools/installation/bootstrap_sources.py --only dinov2 --check
python roboeden/services/functions/launch_stage.py --run "$RUN" --input "$REVIEWED_OBJECT_IMAGE" \
  --environment "$SAM3D_PREFIX" --blender-deployment "$BLENDER_DEPLOY" reconstruction -- \
  env SCENE_ASSETS_SAM3D_PYTHON="$SAM3D_PREFIX/bin/python" \
  python "$ROOT/roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_sam3d.py" \
  --image "$REVIEWED_OBJECT_IMAGE" --prompt 'blue cube' \
  --source-frame 'Bundled synthetic segmentation fixture blue_cube.png' --output "$RUN/smoke"
```

Check that the selected object is the blue cube on the left. If the worker
reports multiple instances, review them before continuing. Run the
[conversion test](../roboeden/services/mcps/asset_conversion/README.md#validation) separately.

## Full distribution checks

Use the `all` profile for the complete inventory and native toolchain.
Check the selected robot in [robot.toml](../runtime/robot.toml). Keep the published
FR3 models intact and use the [synthetic robot test](../roboeden/services/mcps/robot_spheres/README.md#validation-records)
to verify onboarding. These checks also require the
[planning runtime verification](installation.md#4-configure-and-verify).

```bash
python roboeden/tools/installation/bootstrap_sources.py --check
python roboeden/tools/installation/doctor.py --output runs/install/doctor.json
python roboeden/services/functions/manage_mcps.py check --stage support --run runs/install/support
python roboeden/tools/installation/verify_wheels.py --output runs/install/wheels
ROBOEDEN_TEST_GRASPGENX=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest roboeden/tools/validation runtime/libraries/runtime/tests \
  runtime/libraries/robot_interface/tests runtime/libraries/inference_runtime/tests roboeden/stages/scene_replication/observation/functions/tests \
  roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests \
  roboeden/stages/scene_replication/reconstruction/skills/rgbd_scene_assets/tests --import-mode=importlib -q
ROBOEDEN_TEST_SAM3=1 python -m pytest roboeden/stages/scene_replication/reconstruction/libraries/segmentation/tests -q
```

Use `doctor.py --help` for custom environment and deployment paths.
Record what passed, failed or remains untested. A clean-install result
requires new environments. Keep skill development and deployment snapshots
local to the run. Validate real hardware separately.

## Reconstruction CuACD collision generation

The main profile installs CuACD 0.1.0. For separate package setup, see
[collision generation](../roboeden/stages/scene_replication/reconstruction/functions/scene_assets/docs/collision-generation.md#installation-and-acceptance).
Check GPU generation and PhysX cooking with the synthetic fixtures in a fresh directory.

```bash
python roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_collision.py \
  --output runs/install/cuacd-smoke-new
```

For production reconstruction acceptance, repeat the same smoke in its isolated launcher
without `--network`, with the actual Blender deployment found during inventory:

```bash
RUN="$PWD/runs/reconstruction/install-cuacd-new"
DEPLOY="$(realpath "${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/../blender/deployment.json")"
python roboeden/services/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_collision.py" \
  --output "$RUN/cuacd-smoke"
```

Check both `smoke.json` files for successful cooking of the box and annulus
and preservation of the bore. Keep the default backend and report allocation failures.
See [collision generation](../roboeden/stages/scene_replication/reconstruction/functions/scene_assets/docs/collision-generation.md)
for coordinates, output receipts, CLI/MCP usage and runtime file-limit handling.
