# SAPIEN API

`PhysicsScene` is the explicit type name for physics-validation scenes; `Scene` is an alias of the same type.

Applies to `roboeden-sapien 0.2.0`, namespace `roboeden_sapien`.

## Conventions and ownership

All distances are in metres and angles in radians; `T_A_B` is a 4×4 rigid transform from B to A. World Z points up; cameras use OpenCV right/down/forward axes. Inputs must be finite, and rotations must belong to SO(3). Configurations are Pydantic 2 models that reject unknown fields; interfaces revalidate configuration snapshots. Names must match `[A-Za-z][A-Za-z0-9_-]{0,63}`; object, robot, and camera names must be unique, and `ground` is reserved.

One `Scene` owns one physics scene. Calls are sequential; concurrent modifications of the same scene are unsupported, and no background stepping occurs. Use a context manager or `close()` to release resources; after closing, scene calls other than another close raise `RuntimeError`. Returned native objects are valid only while the current Scene is alive and must not be reused across resets.

## Configuration types

Import all configurations from the package root; fields listed below are also constructor keywords. Length-three tuples and matrices may be supplied as JSON lists; units follow this page's conventions.

### `SceneConfig`

| Field | Default | Type and constraints |
|---|---|---|
| physics_hz | 240 | Positive integer; fixed physics stepping frequency |
| gravity | (0,0,-9.81) | Triple; world-frame gravitational acceleration in m/s² |
| ground | True | bool; whether to create an infinite ground plane at z=0 |

### `ObjectConfig`

| Field | Default | Type and constraints |
|---|---|---|
| name | Required | Unique name |
| shape | "box" | box / sphere / mesh |
| body_type | "dynamic" | dynamic / static |
| T_world_object | Identity matrix | Object root to world |
| half_size | (.025,.025,.025) | Positive triple; box half-extents |
| radius | .025 | Positive number; sphere radius |
| visual_mesh | None | Required for mesh; existing absolute file path |
| T_object_visual | Identity matrix | Visual-to-object-root transform; affects only mesh visuals |
| collision_meshes | [] | Nonempty for dynamic meshes; may be empty for static meshes, rendering the visual without collision; at most 300 existing absolute file paths, each loaded by the native convex loader |
| scale | (1,1,1) | Positive triple applied to visual and collision mesh vertices; does not scale visual translation |
| density | 500 | `(0,100000]` kg/m³; mass computed from native geometry and density |
| collision_density_overrides | {} | Dynamic meshes only: zero-based indices in `collision_meshes` mapped to densities in `(0,100000]` kg/m³. Unlisted hulls use `density`. PhysX computes the compound mass, center of mass, and inertia. |
| friction | .7 | `[0,10]`; equal static/dynamic friction |
| restitution | 0 | `[0,1]` |
| color | (.2,.5,.8) | RGB `[0,1]`; used only for box/sphere visuals |

Meshes are not automatically centered or decomposed; visual and collision meshes can store separately centered coordinates and must be explicitly aligned with `T_object_visual`. Callers provide source meshes, textures, and convex components; assets are not downloaded. Convex components may overlap, and computed mass does not represent a real measured object's mass.

An empty `collision_meshes` list for a static mesh supports render-only scene inspection; it produces neither contacts nor support for other objects. Missing collision meshes for a dynamic mesh, or missing `visual_mesh` for any mesh, raises `ValueError` during configuration validation. Static visual-only configurations can be saved and reloaded with `SceneDefinition`.

### `ArticulationConfig`

| Field | Default | Type and constraints |
|---|---|---|
| name | Required | Unique name |
| urdf_path | Required | Existing absolute `.urdf` file path |
| T_world_root | Identity matrix | Root to world |
| fixed_root | True | Fix the robot root |
| initial_joints | {} | Name→native-coordinate mapping covering exactly all movable joints |
| stiffness | 400 | `[0,100000]`; PD stiffness |
| damping | 40 | `[0,10000]`; PD damping |
| gravity_compensation | True | Apply native gravity/Coriolis/centrifugal compensation each physics step |

Finite revolute/prismatic joints are supported. Mimic joints currently require matching scalar types, validated bounds, sibling topology, multiplier 1 and offset 0; the native loader creates physical fixed tendons. Initial states and joint targets must obey coupling; dependent coordinates are not independent controls. Continuous/floating and unsupported joint types are rejected. Force limits use positive finite URDF effort values. URDF mesh paths resolve relative to the URDF directory; package:// is unsupported. Every disable_collisions pair in the adjacent same-basename SRDF applies, without filtering by reason text. Physics uses source collision meshes, not automatically substituted VAMP sphere models.

### `CameraConfig`

| Field | Default | Type and constraints |
|---|---|---|
| name | Required | Unique name |
| T_parent_camera | Identity matrix | Camera to parent frame; world frame when parent is absent |
| parent | None | `(articulation_name, link_name)`, which must exist; None creates a fixed world camera |
| K | None | 3×3 undistorted pinhole intrinsics; positive focal lengths, final row `[0,0,1]`, skew allowed; overrides fovy when supplied |
| width / height | 256 / 256 | Positive integers |
| fovy | 1.0 | Vertical field of view in radians; `.05 < fovy < 3` |
| near / far | .01 / 10.0 | Positive with near < far |

At most 8 cameras. Pixel-center offset is 0.5. Mounts update automatically after physical motion; application code need not set camera world poses.

## Scene interface

```text
capabilities() -> dict
Scene(config: SceneConfig | None = None)
scene.config -> SceneConfig
scene.native -> sapien.Scene
scene.add_object(config: ObjectConfig) -> sapien.Entity
scene.load_articulation(config: ArticulationConfig) -> sapien.physx.PhysxArticulation
scene.set_joint_targets(articulation: str, targets: dict[str,float]) -> None
scene.add_camera(config: CameraConfig) -> sapien.render.RenderCameraComponent
scene.step_simulation(steps: int = 1, *, joint_forces=None) -> None
scene.get_scene_state() -> dict
scene.capture_observation(cameras=None, *, include_segmentation=False) -> dict[str,CameraFrame]
scene.close() -> None
```

- `capabilities` returns dependency availability, versions, and `renderer_verified=False`; it does not initialize the renderer. Actual device acceptance requires scene creation and capture.
- `Scene(None)` uses default SceneConfig; construction creates the native scene, lighting, and optional ground. SAPIEN factory process-wide gravity defaults are restored after creation. Different scenes may use different gravity.
- `add_object` / `load_articulation` return native handles owned by the current scene. At most 128 registered objects and articulations are allowed. URDF initial poses are set only at load time; subsequent motion uses drives, not teleportation. Validation failures after loading remove the unregistered articulation.
- `set_joint_targets` accepts a nonempty name mapping and may update a subset of joints; the entire group is validated before updating. Other targets stay unchanged, and physics does not advance. Loads/contacts may prevent measured positions from reaching targets.
- `add_camera` returns a native camera handle for advanced configuration. It neither captures nor advances physics.
- `step_simulation` accepts Python ints from 1–10000 and rejects bool; it advances a fixed number of physics steps. This bound limits work per call, not wall-clock time. Optional `joint_forces` maps articulation names to finite native-DOF vectors, validated together before mutation. These generalized efforts are added to freshly computed passive compensation each substep (or used directly without compensation). Omitted uncompensated articulations retain their native external-force behavior; explicitly supply zero to clear an earlier effort. Units are N for prismatic joints and N m for revolute joints.
- `get_scene_state` does not advance physics and returns an independent dictionary: `step_index`, `sim_time`, `contact_count`, a list of `cameras` names, `objects[name].T_world_object`, and root transforms, `joints`, `joint_velocities`, `targets`, and native-joint-ordered `joint_limits` for `articulations[name]`. All state values are simulation diagnostic ground truth.
- `capture_observation` takes a sequence of unique registered camera names; None selects all. Empty selections, duplicates, and unknown names raise errors. It updates rendering without advancing physics. Return ordering follows selection ordering. No files are written automatically.
- `native` is an advanced entry point for extending scenes; direct native calls bypass this package's validation. Directly added entities do not enter named registries. Do not independently step/destroy the scene through this entry point, as timing and the bridge would desynchronize.
- `close` is idempotent and releases handles owned by this package; externally retained native objects must also be released and must not be used afterward.

**Exceptions:** Passing an object of the wrong configuration model type raises TypeError. Configuration errors raise Pydantic `ValidationError` (a ValueError subclass); name conflicts, invalid transforms, limit violations, and invalid selections/step counts raise ValueError; unknown articulations/links raise KeyError; use after closing raises RuntimeError. File parsing, native loading, device, and memory errors propagate without conversion to empty results. Low-level failures do not guarantee full transactional rollback; callers should inspect state or destroy and rebuild the scene.

### `CameraFrame`

A frozen dataclass: fields cannot be reassigned, but arrays are writable independent copies from the current capture:

| Field | Type / shape | Semantics |
|---|---|---|
| rgb | uint8 `(H,W,3)` | RGB |
| depth | float32 `(H,W)` | Optical-axis Z in metres; invalid values 0 |
| K | Floating-point `(3,3)` | Actual rendering intrinsics |
| T_world_camera | Floating-point `(4,4)` | Simulation diagnostic ground truth |
| segmentation | uint32 `(H,W)` / None | Native entity IDs when include_segmentation=True, not semantic classes; None when not requested |

This type is for scene diagnostics. Robot perception obtains data through the bridge's `Observation`, which does not return ground-truth camera poses. Use `robot.observation_to_rgbd` to construct algorithm inputs from configured intrinsics and FK extrinsics.

## Bridge connection

```python
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge
from roboeden_sapien import ObjectConfig

backend = PhysicsBackend(PhysicsConfig(default_scene=False))
with SimulatorBridge(backend) as bridge:
    observation = bridge.reset(seed=0)
    backend.scene.add_object(ObjectConfig(name="box", T_world_object=[
        [1,0,0,0], [0,1,0,0], [0,0,1,0.85], [0,0,0,1]]))
    state = backend.scene.get_scene_state()
    assert "robot" in state["articulations"]
```

The bridge owns the Scene lifecycle; the robot is registered as `robot`, and camera names come from the robot's cameras.json. After adding objects through `backend.scene`, new synchronized robot images become available at the next bridge.step. bridge.get_observation returns the last captured snapshot. Advance controlled scenes only through bridge.step, never directly through scene.step_simulation or by changing `robot` joint targets. reset closes the old Scene and creates a new one, invalidating old handles.

## Shared scene declarations and diagnostic poses

`SceneDefinition(config=SceneConfig(), objects=[], articulations=[], cameras=[])`
uses the same validated component configurations as `Scene`. Names are globally
unique and `ground` is reserved. `definition.build(Scene)` creates the configured
scene, adds articulations, objects and cameras, and closes it if construction
fails. `definition.apply_to(scene)` adds the entries to an existing SAPIEN or
geometry scene without stepping; it does not replace the existing scene's global
configuration. Application is sequential and a later failure does not undo earlier
entries. Serialize with `model_dump(mode='json')` and load with `model_validate`.
Absolute mesh/URDF paths, mesh scale and visual-local transforms are preserved.
If cleanup also fails during `build`, the original construction exception is
preserved and the cleanup error is attached as an exception note.

`scene.get_scene_definition() -> SceneDefinition` returns independent initial
configuration copies for objects, articulations and cameras added through the
wrapper. Runtime motion and direct native additions are excluded. The declaration
rebuilds the same initial geometry in a new `roboeden_sapien.Scene`.

The following diagnostic methods require an open scene. They raise `KeyError` for
unknown names and do not expose values through a bridge `Observation`:

- `get_link_pose(articulation, link) -> ndarray (4,4)`: world pose of a URDF link.
- `get_object_pose(name) -> ndarray (4,4)`: independent current world pose.
- `get_object_config(name) -> ObjectConfig`: independent initial configuration.
- `set_object_pose(name, T_world_object) -> None`: validate and set a rigid pose
  without advancing physics; does not rewrite the initial declaration.

World poses follow the same metre/radian `T_A_B` convention as scene inputs.
