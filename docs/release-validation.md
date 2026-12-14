# Release validation

Run these commands from the repository root. Use fresh output paths under
`runs/`. See [reproduction](../stages/evaluation/README.md) for the comparison protocol.

## CPU checks

Use a Git checkout on Linux with Python 3.11. The following checks require
no GPU, model downloads or API key. The tests use a local HTTP fixture.

```bash
python3.11 -m venv runs/validation/cpu
source runs/validation/cpu/bin/activate
unset PYTHONPATH LD_LIBRARY_PATH
python -m pip install -c support/config/runtime-constraints.txt -e . 'pytest>=8,<9' 'jinja2>=3.1,<4' 'numpy>=1.26,<2'
python -m pip check
python support/functions/bootstrap_sources.py --only vamp --check
PYTHONPATH="$PWD/libraries/robot_interface/src:$PWD/libraries/runtime/src" python -m pytest -q tests
deactivate
```

These tests cover official pack compatibility and checksums, planner input
handling, a local provider relay, graph selection and offline handoff checks.

## FR3 planning checks

Activate the [main environment](installation.md#2-install-the-software) with the full stage packages.
Use Bash for brace expansion. The C++ reference tests need a compiler and
Eigen. The optional SM 8.9 checks require a matching GPU. The two reverse
planning suites also define cases for a separate Panda publication, so the
FR3 selection excludes that parameter.

```bash
python -m pip check
roboeden doctor
python support/functions/verify_installation.py --perception --output runs/install/fr3-runtime.json
ROBOEDEN_RUN_NATIVE_TESTS=1 python -m pytest -q --import-mode=importlib \
  libraries/robot/tests/test_{batch_track_scheduling,build,drawer_fast_path,jacobian_replay,native_runtime,pose_step}.py \
  libraries/robot/tests/test_native_support.py::test_exact_baseline_patch_idempotence_and_unknown_rejection \
  libraries/robot/tests/test_native_support.py::test_native_capt_masks_against_scalar_and_brute_force \
  libraries/robot/tests/test_native_support.py::test_native_capt_batch_updates_against_rebuild_and_brute_force \
  libraries/grasping/tests/test_{contact_policy,geometry_accel,grasp_fast,screening,sphere_cloud,support}.py \
  libraries/pointcloud/tests stages/task_development/agent_generated/action_tools/tests -k 'not libero_panda'
```

Check the reported kernel availability for the host architecture. The GPU
suite compares accelerated and reference paths, including FR3 drawer queries,
trajectory scheduling, view selection, gripper geometry and collision masks.

## System integration

Use the full [installation and stage acceptance procedure](installation.md#5-layered-acceptance)
for independent wheel imports, segmentation, isolated reconstruction,
editing, geometry conversion and synthetic robot onboarding. For additional
checks on the installed main environment, use the following commands.

```bash
python -m pytest -q support/tests
ROBOEDEN_NATIVE_TESTS=1 ROBOEDEN_CUDA_RECORDING_TESTS=1 ROBOEDEN_TEST_SIM=1 \
  python -m pytest -q libraries/runtime/tests/test_recording_steps_native.py \
  stages/reconstruction/functions/scene_assets/tests/test_bundle_physics_sapien.py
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
