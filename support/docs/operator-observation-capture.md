# Original-scene capture (standalone diagnostic)

For new task designs use the [Stage 2 reconstruction input](imagination-input.md).
The historical capture and export commands below are not inputs to Imagine.

`support.functions.capture_operator_observation` constructs an explicitly supplied
original scene and calls `SimulatorBridge.reset()` and `get_observation()`.
It sends no action commands and performs no additional settling. This is initial
simulation evidence, not hardware or task-execution validation. Each invocation
requires a new output directory and owns/closes only its own simulator.

Run from the repository root. Use a Python environment with SAPIEN, NumPy,
SciPy, Pydantic and Pillow already available. Local source libraries can be
selected without installing or modifying that environment:

```bash
export PYTHONPATH=".:libraries/sapien/src:libraries/robot/src:libraries/simulator_bridge/src:libraries/robot_interface/src${PYTHONPATH:+:$PYTHONPATH}"
export OBSERVATION_PYTHON="${OBSERVATION_PYTHON:-python}"
export OBSERVATION_OUTPUT="${OBSERVATION_OUTPUT:-runs/operator_observations}"
"$OBSERVATION_PYTHON" -m support.functions.capture_operator_observation \
  --scene-config simulation_human/scenes/storage_tests_v1/01_cabinet_mugs_bowls/config.json \
  --scene-builder simulation_human/scenes/storage_tests_v1/build.py \
  --robot-selection robot.toml \
  --camera-config simulation_human/scenes/storage_tests_v1/01_cabinet_mugs_bowls/cameras.json \
  --initial-joints simulation_human/scenes/storage_tests_v1/01_cabinet_mugs_bowls/initial_joints.json \
  --output "$OBSERVATION_OUTPUT/pb002" --seed 83
```

For the November 2026 captures, `OBSERVATION_PYTHON` selected the existing
`roboeden-sapien` Conda environment's `bin/python`; the PYTHONPATH above is the
exact source-path setup used to run the old environment against current code.
For a portable equivalent, set `OBSERVATION_PYTHON` to
`$(conda run -n roboeden-sapien python -c 'import sys; print(sys.executable)')`.
No environment installation or mutation is required.

The common builder is `simulation_human/scenes/storage_tests_v1/build.py`.
For the other captures, substitute the scene directory consistently in all
three scene-specific arguments and use the corresponding output identifier:

| Capture | Scene directory under `simulation_human/scenes/storage_tests_v1/` |
| --- | --- |
| pb002 | `01_cabinet_mugs_bowls` |
| pb003 | `02_drawers_stationery` |
| pb004 | `03_kettle_three_mugs` |
| pb005 | `04_rack_two_mugs` |
| pb006 | `05_two_drawers_six_blocks` |

Each snapshot includes original configured camera PNGs, `agentview.png` (a
labeled horizontal RGB contact sheet), measured `robot_status.json`, and
`observation.json` containing capture time, reset seed, source/configuration
hashes and model input allowlist. `private_provenance/` is host-only scene
construction evidence. Never pass it, configuration entities, object poses,
segmentation, or arbitrary observation extras to the model. Historical image-only designs used these captures. Preserve the original camera
calibration even when its field of view crops part of the scene.

The CLI explicitly guards the verified seven-joint `fr3_real` single-arm profile.
It rejects other robot profiles rather than labeling them single-arm implicitly.
The reusable `export_robot_status(observation, robot_id, arm_groups, grippers=...)`
requires one explicit arm group covering every measured arm joint in order.

Offline validation:

```bash
python -m pytest -q support/tests/test_capture_operator_observation.py
```

## Standalone metadata export

The standalone exporter is:

```bash
python -m support.functions.export_operator_scene_config \
  --observations "$RUN/observations" \
  --output "$RUN/simulator_observations"
```

It adapts the task design simulator inventory schema to RoboEden's scene
configuration and URDF assets. Entity IDs remain actual scene instance names;
part and joint IDs are `instance__urdf_name` so repeated assets remain distinct.
Original URDF names are retained separately. Metadata includes fixed/free root
status, joint axes and limits, declared reset joints and supports, poses, and
collision bounding boxes. No source task goals or language instructions are
forwarded. No receptacle annotations are invented; `asset_regions` is empty for
assets without such annotations. Collision boxes do not certify free interior
volume, robot reachability, or successful execution.

Original image captures did not record asset-file hashes. The exporter records
current URDF and collision-file hashes, verifies authored configuration and
builder hashes against the capture, and preserves this historical limitation in
provenance. Current asset contents cannot retroactively prove historical capture
asset bytes. RGB and measured robot-status files are copied byte-for-byte.
