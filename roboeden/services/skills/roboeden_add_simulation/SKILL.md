---
name: roboeden-add-simulation
description: Add a simulated scene or prototype a backend for RoboEden. Experimental, not complete.
---
# Add a simulation (experimental)
For a SAPIEN scene, provide a host-private create_scene(config_path, output) that
returns a SceneDefinition, with metric units, collision geometry and joint limits.
Bind a real robot profile, camera calibration and initial joints in a manifest.
Write newly generated geometry only to the supplied output. Never return object
poses, hidden labels, evaluator cameras or task rewards to the agent.

For a different engine implement SimulatorBackend behind SimulatorBridge; see
[lifecycle, units and frames](../../../../runtime/libraries/simulator_bridge/README.md).
Map absolute arm joint targets in the declared order plus normalized gripper
opening; return measured joints, aligned uint8 RGB and float32 optical-axis Z
in metres. Observation reads must not advance a paused simulation, and close
must release the instance. Keep simulation truth on the host. A new engine
also needs independent integration for camera rendering, recording and
development checkpoint support before it can replace SAPIEN across stages.

Use the main environment: run python -m roboeden.cli.sim_smoke --output
runs/local/bridge-smoke.json from the checkout root. This exercises a table,
a block, a camera, twelve controlled steps, a measured joint displacement
and reset on the reference backend. Repeat the contract with your backend.
This check does not validate a second engine, grasp success or physical hardware.
