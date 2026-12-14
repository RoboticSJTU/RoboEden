# Campaign Asset Preparation Interface

Applies to `scene-assets-mcp` 0.2.0, registered MCP name `scene-assets`, implemented by `scene_assets_mcp.agent_bundle`. This tool performs local file operations without model inference and does not start a campaign.

## Invocation

```text
prepare_agent_bundle(run_directory: str, output_directory: str, agent_config: str, bundle_config: str | None = None) -> dict
```

| Parameter | Constraints |
|---|---|
| run_directory | Required resolved absolute path to a `recorded_rgbd` reconstruction run containing run.json and delivery/delivery_manifest.json. An explicitly selected runtime must be inside that run. |
| output_directory | Required resolved absolute path. Must not exist or contain/be contained by the run directory. Creates a new directory; failures clean this call's staging without modifying source assets. |
| agent_config | Required resolved absolute path to unified runtime TOML, used by `load_runtime_configuration` and `Robot.load_parameters` to resolve robot, cameras, and deployment fingerprints. |

Example MCP client call (the caller resolves placeholders from this run's relative paths; JSON does not expand variables):

```json
{
  "name": "prepare_agent_bundle",
  "arguments": {
    "run_directory": "<resolved reconstruction run>",
    "output_directory": "<resolved output directory>",
    "agent_config": "<resolved runtime config>"
  }
}
```

The same implementation is callable from Python:

```python
from pathlib import Path
from scene_assets_mcp.agent_bundle import prepare_agent_bundle
result = prepare_agent_bundle(
    run_directory=str(Path("runs/reconstruction/pb001/reconstruction_run").resolve()),
    output_directory=str(Path("runs/reconstruction/pb001/agent_bundle").resolve()),
    agent_config=str(Path("runs/reconstruction/pb001/agent_config.toml").resolve()),
)
print(result["directory"])
```

Returns `status="completed"`, absolute directory/scene/catalog/manifest paths, world_frame, entity_count, file_count, bytes, simulation, and campaign_started. Success proves only preparation completion. simulation is always `not_run` and campaign_started is false; no modeling-process or quality-review descriptions are carried over.

`ValueError` indicates unsupported formats, calibration, identity, or resource boundaries; `FileExistsError` indicates an existing target. I/O, JSON/XML/GLB parsing, and Pydantic validation exceptions are preserved and returned by MCP as tool errors. Invalid inputs never produce false success. Each call synchronously validates, copies, and locally reads models without GPU loading or downloads. Different targets may be processed independently, but only one call can publish a given target. Callers must not modify inputs or deployment configuration concurrently.

## Coordinates and Input Boundaries

Currently supports selected RGB-D deliveries using `roboeden-relative-scene-v1` and world_frame `First recorded OpenCV camera: X right, Y down, Z forward; metres`. Recorded frames must explicitly identify `robot_base_link`, matching the supplied robot configuration's root identity. Missing/mismatched identities are rejected rather than guessed for old recordings.

The tool validates the delivery SHA256 manifest, frozen camera_poses/recording_provenance input hashes, and recording frames hash, then uniquely matches the first reconstruction-camera frame to the recording camera. It uses publicly recorded robot-root information and calibrated FK, not source-object ground truth:

`T_base_source = inverse(T_recording_world_base) @ T_recording_world_camera0`

`T_A_B` maps coordinates from B to A; matrices are 4×4, lengths in m, angles in rad. Left-multiply rigid-body and furniture-root poses by this matrix; apply rotation only to gravity and light directions. Preserve the meaning of model-local meshes, visual offsets, URDF joint origins/axes, dimensions, and masses. Remove inspection cameras; the current robot runtime provides actual cameras.

Omit `render_settings` or use `{}` to keep native simulator lighting. A directional-light override requires a finite, nonzero three-component `direction` in the source frame. Supply `ambient` and `color` as finite nonnegative RGB triples to match the reviewed render. For older inputs, export fills only missing RGB fields with the native simulator defaults: `ambient = [0.4, 0.4, 0.4]` and `color = [2, 2, 2]`. Explicit malformed values fail packaging; export never changes the source delivery.

`bundle_config` is an optional resolved absolute TOML path. If omitted, use wheel-packaged `scene_assets_mcp/bundle.toml`, whose repository entry is `roboeden/stages/scene_replication/reconstruction/config/bundle.toml`. Its sole field is:

```toml
[physics]
joint_damping = 0.2
```

The value must be finite and nonnegative. Zero is valid; booleans/strings are invalid. Set all movable scene-joint URDF dynamics.damping and scene articulation.damping consistently; fixed joints are unchanged. Do not alter robot control, friction, stiffness, limits, mass, or contact parameters. Modify only new copies. `physics_config.json` records the configuration source/value; recompute URDF/local-parameter hashes. Previously published scenes are never silently rewritten.

Supported model formats are GLB/glTF, OBJ/MTL, STL, PLY, and URDF, including relative texture/buffer dependencies. Source hashes must cover every resource. External URLs, absolute resource paths, and references escaping the source bundle are forbidden. MTL texture lines containing options or paths with spaces are unsupported and raise errors rather than losing textures. Model resources must already be organized under objects/name or furnitures/name, with mesh scale baked. The tool does not execute source-directory Python or README instructions.

## Outputs and Consumption

- `bundle.json`: scene/model-parameter entry points, robot deployment paths, and fingerprints.
- `scene.json`: reconstructed initial placement in robot-base coordinates, retaining the relative-scene schema for scene-management consumers.
- `assets.json`: name-indexed categories, model/URDF, metadata, and preview paths.
- `objects/<name>/`, `furnitures/<name>/`: required runtime geometry, collision, material dependencies, and each asset.json/preview. Primitive tables reference a scene-context preview.
- `model_parameters.json`: local bounds, visual offsets, joint origins/axes/limits, and actual configured physical parameters; excludes current world poses and joint states.
- `sha256.json`, `README.md`: integrity and reading instructions.

Include `recording/manifest.json` and its complete dependencies: original reconstruction and companion videos, synchronized RGB-D frames, measured robot joints/root and camera poses, calibration, segment/cut annotations, and the recorded robot deployment. Preserve original timing and bytes; hash all files. These are offline validation inputs, not simulator checkpoints or source-object ground truth. Missing required input fails packaging; do not silently publish RGB-only validation data. Do not copy source scenes, object ground-truth poses/masks, intermediate candidates, scripts, logs, duplicate reports, old task-acceptance thresholds, or quality-review descriptions. Conversion is checked internally; external validation reports may preserve conversion checks. Agent-facing asset entry points describe only the current model set. Robot configuration/models remain external deployment dependencies, while scene-model resources are self-contained and do not require the source reconstruction directory to remain available.

The scene host maps robot_base poses into the runtime world using the unified configuration's Robot parameter `initial_robot_base_pose_world`: `T_world_object = T_world_base @ T_base_object`, likewise for furniture roots. Apply only rotation to gravity/light directions. Preserve local mesh/URDF transforms; do not additionally apply recording-camera transforms or default tabletop placement. See the [Scene Host](../../../../../../../runtime/libraries/runtime/README.md) for runtime entry points.

The agent system directly uses joint/object physical parameters in bundled `scene.json` and URDFs rather than inventing or overriding them. The scene host applies contact materials and joint friction from `shape_estimates`; SceneDefinition and URDF supply other parameters. Layout tests may change only position, orientation, object combinations, and initial states within joint limits.

Before manipulation-ready handoff, each articulated export must pass the reconstruction [physical mobility check](../../../skills/rgbd_scene_assets/subskills/articulated-object-urdf/references/mobility.md) with its actual collision resources and delivered runtime parameters, including relevant assembled obstacles and loads. Initial interpenetration, collision-induced binding or unintended travel stops block delivery. Directly positioned open previews, successful collision generation and resource closure do not prove movable travel. Keep opening/closing effort and motion evidence outside the bundle; do not change the bundle schema or hide a failure through collision filtering, lower friction or extreme force.

Bundles preserve an export-time runtime-configuration summary and Robot-parameter fingerprint so hosts can identify resource/calibration versions. These records do not indicate simulation was loaded or executed. Scene poses and initial_joints are management-side information. Runtime planners/actions still need current-image boxes and valid RGB-D to establish current associations; recorded placement must not provide answers for unknown layouts.

## Development and Validation

Reuse the installed SAPIEN Python environment. Preparation additionally requires repository `roboeden-sapien`, `roboeden-robot`, and `roboeden-runtime`, declared in the preparation extra. Install them through the repository installation workflow; do not seek same-named substitutes online.

```bash
python -m pytest roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests/test_agent_bundle.py -q
python roboeden/services/functions/manage_mcps.py check --stage reconstruction --run runs/install/reconstruction
```

These local tests do not establish physical stability, reachability, or autonomous planner capability. Validate actual tool-protocol calls and scene loading separately.

The runtime selection in `bundle.json:robot` places the base and cameras for a **new**
episode. For **recorded** observations use `bundle.json:recording`, then the recording
manifest's `robot_configs`, `robot_id`, `camera_config` and measured `joint_order`.
These mirror the verified Scene observation binding, not the runtime selector. The capture and
runtime world origins need not coincide. See the [recording frame equations](../../../skills/rgbd_scene_assets/references/recorded-input.md#recording-world-is-not-the-deployment-base).
