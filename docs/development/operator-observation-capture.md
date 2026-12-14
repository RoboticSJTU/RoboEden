# Original-scene capture (standalone diagnostic)

For new task designs use the [scene reconstruction input](imagination-input.md).
The historical capture and export commands below are not inputs to Imagine.

`roboeden.services.scene_tools.capture_operator_observation` constructs an explicitly supplied
original scene and calls `SimulatorBridge.reset()` and `get_observation()`.
It sends no action commands and performs no additional settling. This is initial
simulation evidence, not hardware or task-execution validation. Each invocation
requires a new output directory and owns/closes only its own simulator.

Run on the trusted host from the repository root in the installed main
environment. Use a fresh output directory for each snapshot. This example
uses the packaged [CD001 scene](../../roboeden/simulation/scenes/cd001/README.md).

```bash
RUN="$(mktemp -d runs/operator-observation.XXXXXX)"
SCENE=roboeden/simulation/scenes/cd001
python -m roboeden.services.scene_tools.capture_operator_observation \
  --scene-config "$SCENE/config.json" --scene-builder "$SCENE/build.py" \
  --robot-selection runtime/robot.toml --camera-config "$SCENE/cameras.json" \
  --initial-joints "$SCENE/initial_joints.json" \
  --output "$RUN/observations/cd001" --seed 83
```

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

## Standalone metadata export

Run the exporter in the same shell after capture.

```bash
python -m roboeden.services.scene_tools.export_operator_scene_config \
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
