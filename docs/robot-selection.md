# Robot Selection

The [runtime/robot.toml](../runtime/robot.toml) is the single project-wide robot
selection. Change its pointer, not robot IDs or copies of robot parameters:

```toml
schema_version = 1
robot_config = "resources/robots/fr3_real/robot_config.json"
```

The path is relative to this file. The selected `robot_config.json` remains the
source of robot identity, camera-file location, joint names, limits, gripper
endpoints, geometry and native-binding metadata. Do not repeat those fields in
the selector. A new selection must reference an onboarded, validated package.

## Consumers

- Runtime and reconstruction TOML files use `[robot] selection = "<relative path
  to runtime/robot.toml>"`. They do not repeat `robot_id` or `robot_configs`.
- The capture policy template uses `robot_selection = "runtime/robot.toml"`, relative to
  the repository root like its other launch inputs.
- Private capture and Stage 4 hosts receive `--robot-selection runtime/robot.toml`.
  `--camera-config` is an optional deployment-specific calibration/base/initial-state
  override, not a second robot selection. An omitted `--camera-name` is derived
  when exactly one robot-mounted camera exists; otherwise supply it explicitly.
- `load_selection()` returns the selected profile and derived paths/identity.
  `Robot.load_parameters()`, `RobotRegistry().robot()`, and `GraspGenerator()`
  follow it. Explicit robot IDs remain supported for model-specific tools and tests.
- Source-deployment `PhysicsConfig()` uses the selected package. Its generic demo
  objects are placed in robot-base coordinates; original-scene hosts disable that
  demo and use their explicitly supplied scene.

The sample simulator camera override in the [skill learning seed](../roboeden/stages/skill_learning/seed/config.toml) and the
source-scene camera/initial-joint presets belong to their particular deployment.
After switching robot models, supply matching deployment calibration and initial
joints; incompatible joint/camera names fail instead of being silently relabeled.
No host chooses an original scene or robot implicitly.

## Run Snapshots and Reproduction

Hosts copy the chosen package into the new run and write a runtime pointer to that
copy's `robot_config.json`. Effective calibration and initial-pose overrides are
materialized there. Scene observation's self-contained `deployment/robot.toml` uses the same
pointer form; Reconstruction and Stage 3 consume that run's snapshot, not a later global
selection. Derived run metadata may record identity and hashes as evidence; it is
not another maintained configuration source.

Changing the project selector does not mutate an active host, old recordings,
completed bundles or previous success evidence. Existing run configurations using
explicit `robot_id`, `robot_configs` and `camera_config` remain readable for
reproduction, but new maintained templates must use the pointer form. Do not mix
both forms in one `[robot]` table.

A standalone simulator wheel retains a release fixture for use without a checkout;
it is not a second project selector. Wheel-only applications should supply a robot
package explicitly. Source deployments can locate the checkout through
`ROBOEDEN_ROOT`; no workstation-specific path belongs in the selector.

`load_robot_configuration("runtime/robot.toml")` can also consume the selector directly when only robot metadata is needed. Full runtime configurations still provide inference/application settings separately.
