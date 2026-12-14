# Robot API

Applicable version: `roboeden-robot 0.1.4`. Namespace: `roboeden_robot`.

Quick reference: [Discover models](#discover) · [Load registry](#robotregistry) · [Get robot](#robotregistryrobot) · [Model description](#modelspec) · [Robot and cameras](#robot-and-camera-configuration). See [Motion Planning API](api.md) for collision/planning methods and the [development guide](development.md) for configuration/builds.

### `discover`

```text
discover(robot_configs=None, *, robot_id=None, model_kind=None) -> dict[str, ModelSpec]
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `robot_configs` | `str / pathlib.Path / None` | `None` | Configuration root containing robot subdirectories |
| `robot_id` | `str / None` | `None` | Discover only this robot; None scans all robots |
| `model_kind` | `str / None` | `None` | Validate only this kind, e.g. gripper; None discovers all kinds |

**Returns:** Model-description dictionary keyed by `robot_id/model_kind`. Only models with `*_vamp.json` are included; unpublished URDF models are skipped.

**Behavior:** Checks publication format, paths, file hashes, joint mappings, limits, and point-cloud filtering configuration without loading dynamic libraries. Directory resolution order: explicit argument, `ROBOEDEN_ROBOT_CONFIGS`, then repository discovery upward from package source.

**Exceptions:** `FileNotFoundError` for missing directories/files; `ValueError` for no published models, hash mismatch, or invalid configuration. Corrupt-file parsing follows standard I/O/JSON exceptions.
A specified robot_id without a corresponding published model raises `KeyError`. Filtering precedes resource validation; unselected robots/models are neither read nor validated.

### `RobotRegistry`

```text
RobotRegistry(robot_configs=None, *, native_dir=None, robot_id=None, model_kind=None)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `robot_configs` | `str / pathlib.Path / None` | `None` | Configuration root; default resolution matches `discover` |
| `native_dir` | `str / pathlib.Path / None` | `None` | Explicit directory containing `build.json` and the extension library |
| `robot_id` | `str / None` | `None` | Optional robot filter applied before configuration validation |
| `model_kind` | `str / None` | `None` | Optional model-kind filter before resource validation; bindings may contain other models, but only selected identities must match |

**Loading:** Explicit `native_dir` takes precedence. Otherwise read the selected robot's `python_bindings` publication record; search build caches only if no publication record exists. Missing/mismatched recorded builds fail directly, without silent fallback.

For multiple robots without `native_dir`, bindings load separately in `robot(id)`. The root registry's `backend`, `native_dir`, and `build_info` are then `None`; access native types through the selected `robot.motion_planning.backend`.

**Readable attributes:** `root: Path`, `models: dict[str, ModelSpec]`; after loading, `native_dir: Path`, `build_info: dict`, and `backend: module`.

**Exceptions:** Inherits `discover` errors. Unknown `robot_id` raises `KeyError`; no matching build cache raises `RuntimeError`; ABI, model-identity, or extension-hash mismatch raises `ValueError`. Extension-loading failures propagate.

### `RobotRegistry.robot`

```text
registry.robot(robot_id, model_kind="robot", *, camera_config=None) -> Robot
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `robot_id` | `str` | Required | Published robot ID |
| `model_kind` | `str` | `"robot"` | Model key in `robot_config.json.models`, e.g. `"gripper"` |
| `camera_config` | `str / Path / None` | `None` | Optional camera JSON, relative to the robot directory or an absolute path within it; None uses the profile declaration; does not rebuild or replace the mechanical model |

**Returns:** A `Robot` with camera configuration and `motion_planning: MotionPlanning`; direct construction is unnecessary. Reads/validates the camera file (schema=2, mechanical robot ID, parent link, K, rigid transform). Each Robot owns a separate camera snapshot. Paths outside the robot directory or identity mismatches raise ValueError; missing files propagate FileNotFoundError. Both ends must use the same camera_config when paired with SimulatorBridge.

**Exceptions:** Missing models raise `KeyError`; mismatched compiled joint order, EEF, limits, or published joint partition raises `ValueError`. Lazy-loading errors match `RobotRegistry`.

### `ModelSpec`

A frozen dataclass returned by `discover`, describing a published model; normally created by discovery.

| Field / property | Type | Description |
|---|---|---|
| `robot_id`, `kind` | `str` | Robot ID and model kind |
| `module`, `class_name` | `str` | Native submodule and C++ class names |
| `manifest`, `header` | `Path` | Resolved published manifest/header paths |
| `joint_names`, `joint_types` | `tuple[str, ...]` | Kernel joint order and URDF types |
| `limits` | `tuple[tuple[float, float], ...]` | Lower/upper bounds in joint order |
| `root_link`, `end_effector` | `str` | Root link and published EEF name |
| `hashes` | `dict[str, str]` | File/configuration hashes |
| `planning_indices` | `tuple[int, ...]` | Published arm-partition indices; empty without a partition; arbitrary runtime locking does not depend on this partition |
| `self_filter_extra_margin_m` | `float` | Global extra filtering margin |
| `key` | `str`, property | `robot_id/kind` |

`spec.identity() -> dict` returns the model identity used for build matching; `hashes` excludes `profile`, so changing only filtering configuration does not require rebuilding. This is not a complete configuration serialization.

## `Robot` and camera configuration

Obtain through `registry.robot(...)`. Construction reads `robot_config.json`, the published model manifest, and its `cameras` reference. Camera configuration requires schema 2, matching robot ID/base link, unique names, existing parent links, undistorted pinhole intrinsics, and rigid mounting transforms. Unknown/corrupt formats are rejected; file/JSON errors propagate.

| Property | Type / shape | Description |
|---|---|---|
| `robot_id` | str | Configured robot ID |
| `joint_names` | tuple[str,...] | Complete model joint order |
| `limits` | float64 `(D,2)` | Model joint limits |
| `spec` / `registry` | ModelSpec / RobotRegistry | Publication description and actual registry |
| `motion_planning` | MotionPlanning | Bound planning submodule; see [API](api.md) |
| `current_vamp_environment` | VampEnvironment / None | Most recently prepared body-only-filtered environment; reading does not refresh it and may refer to an older observation |
| `cameras` | Read-only Mapping[str,CameraConfig] | All cameras in configuration order |
| `initial_base_pose` | float64 `(4,4)` | Initial configured `T_world_root`, not a current measurement |
| `attachment` | dict / None | Independent copy of the latest successfully generated attachment, with `spheres` and `T_eef_object` as below. None before generation or after clearing. Read-only property; modifying returned arrays does not affect Robot. |
| `observed_configuration` | ObservedConfiguration | Raw joints, planning joints, and boundary corrections from the latest successful `observation_to_rgbd`; each read returns an independent copy. Raises RuntimeError before a successful observation. |

`CameraConfig` is a frozen dataclass with `name`, `parent_link`, `width`, `height`, `K`, `T_parent_camera`, and `pixel_center_offset`. K is `(3,3)` and mounting transform `(4,4)`, both read-only copies. Pixel-center offset comes from `intrinsics.pixel_center_offset`, defaulting to 0.5 to match SAPIEN.

Configuration is a construction-time snapshot; recreate after model/camera-file changes. Loading initializes no CUDA, rendering, downloads, or compilation. Independent gripper models support planning, but their root differs from full-robot camera configuration, so full-robot camera FK is unavailable.

### `Robot.prepare_vamp_environment`

```text
robot.prepare_vamp_environment(*, context=None, point_radius=None,
    query_radius_range=None, config_path=None) -> VampEnvironment
robot.clear_vamp_environment() -> None
```

| Parameter | Type / default | Contract |
|---|---|---|
| context | ObservationContext / None | None selects Robot's latest successful observation; explicit input must be that observation or its camera subset, retaining the same joints / root / EEF and camera-frame references |
| point_radius | float / None | Finite nonnegative point-sphere radius in m; None reads shared configuration |
| query_radius_range | `(r_min,r_max)` / None | Positive finite m covering all robot sphere radii; None uses the model range; payload queries must also cover payload sphere radii |
| config_path | str / Path / None | Shared TOML path; None uses package configuration for voxel, point-sphere, and workspace radii |

The first request fuses current RGB-D into voxels, converts to model-root coordinates, retains voxel centers inside the spherical workspace centered on the robot base with radius `motion_planning.workspace_radius_m` (inclusive boundary, default 1.5 m), then filters robot-body points using raw measured joints and builds one updatable CAPT. The base environment neither reads/filters Robot's saved attachment nor adds payload collision geometry. New observations only save snapshots. Request the environment on demand; subsequent calls batch-add/delete GPU integer voxel keys and save the latest base result. Identical observations/parameters reuse it directly, avoiding repeated fusion/filtering/tree construction.

Changes to workspace radius, point radius, voxel resolution, root transform, or a required wider query-radius range rebuild the tree and record the reason in metrics; narrower requests may reuse an existing covering range. Camera-set changes compare complete current occupancy in the same fixed world grid. Missing cells are deleted; occlusion/unknown regions are not inferred, matching [voxel updates](contexts.md#voxel-driven-incremental-contexts).

Returns Robot's current base handle. Later successful requests may update its context/public attributes in place; it is not a historical snapshot. Use fork_context or derive for independent geometry. Reading current_vamp_environment alone does not ensure current observations; prepare before querying. clear_vamp_environment only releases Robot's reference, leaves independent derived environments intact, and clears neither observations nor attachment.

**Exceptions:** No observation raises RuntimeError; wrong context type raises TypeError; another Robot's, stale/forged snapshots or invalid radii raise ValueError. Voxel/filter/native errors propagate. Validation, fusion, or filtering failure preserves the previous base environment. Device/memory failures during local updates may already have mutated native objects: Robot clears its cache and callers must discard earlier base handles. Updates, derivation, and queries share the model lock. External code must not mutate owned arrays, Tensors, or contexts in place.

### `VampEnvironment`

Obtain from prepare_vamp_environment / derive, not direct construction. Base handles update with Robot's on-demand preparation; derived handles are neither saved back nor updated by Robot.

| Property | Meaning |
|---|---|
| observation | Corresponding read-only ObservationContext |
| context | PlanningContext for IK, state/motion collision checks, and planning |
| voxels | Current CUDA VoxelGrid retaining integer voxel identity; read-only contract |
| raw_pointcloud | **Voxel centers** before workspace/body filtering, CPU float32 `(N,3)`, root coordinates in m; not raw per-pixel points |
| pointcloud | Workspace/body-filtered CPU float32 `(M,3)`, independent read-only array for geometric association/diagnostics |
| point_radius / query_radius_range | Created or reused radii/range in m |
| body_only | True for base environments; False for payload-derived environments |
| metrics | Independent dictionary; operation is build / update / reuse / derive; includes raw/current counts, additions/deletions, leaf statistics, observation_id, stages_ns, total_ns |

Workspace configuration resides in `runtime/libraries/config.toml` and is reread on every prepare. Initial construction and updates use the same bound; changing radius forces rebuilding. Raw RGB-D/raw_pointcloud remain uncropped; payload derivation inherits the base range. Obstacles outside the sphere are not collision-checked in this environment; adjust configuration for different robots or large payloads. Explicit lower-level `MotionPlanning.prepare_context/update_pointcloud` preserves caller-supplied geometry/point-ID contracts without hidden cropping.

Metrics also include `workspace_radius_m`, `workspace_points` (before body filtering), and `workspace_excluded_points`.

stages_ns records actually executed voxelize, pointcloud, workspace_filter, body_filter, voxel_selection, capt_build / capt_update or fork, attachment_filter, capt_delete stages. Each measures wall-clock at CUDA synchronization boundaries. total_ns starts after acquiring the model lock and includes in-lock adaptation/maintenance; outer calls may additionally include lock waiting/first imports. Reuse has no substages, not an empty-difference computation. These are subcomponents of caller-side timing, not additional costs to sum again; analyze first-GPU-operation and warm-state costs separately.

### `VampEnvironment.derive`

```text
base.derive(attachment, *, include_attachment=True) -> VampEnvironment
```

attachment is a required sphere-array/EEF-relative-transform mapping, following the [payload contract](contexts.md). Only body_only base environments can derive. Payload points are filtered at the observation's measured pose, CAPT is copied, and corresponding voxel IDs are batch-deleted from the copy. The base point set and Robot.current_vamp_environment remain unchanged; subsequent base updates do not affect derived environments. Filtering currently reuses the native body/payload filter, so it still evaluates body predicates on base points; this time counts in attachment_filter.

include_attachment is bool, default True, adding payload collision geometry with sphere radii inside the base query range. False still removes payload points but checks only robot/environment, for an explicitly caller-chosen contact policy. Invalid parameter types/source environments/radius ranges fail before returning a derived result without contaminating the base. Derivation consumes independent CPU/GPU memory, reclaimed after references are released. CAPT copying costs real time; it is not shared zero-copy storage.

Run this synthetic observation example from the repository root with the published FR3 and CUDA. It executes no physical motion.

```python
from types import SimpleNamespace
import numpy as np
from roboeden_robot import RobotRegistry

robot = RobotRegistry('runtime/resources/robots').robot()
q = robot.configuration(robot.limits.mean(axis=1))
observation = SimpleNamespace(
    robot_state=SimpleNamespace(joint_names=robot.joint_names[:7],
        joint_positions=q[:7], gripper_joint_positions=q[7:]),
    robot_base_link=robot.spec.root_link, robot_base_pose_world=robot.initial_base_pose,
    images=[SimpleNamespace(name=name, rgb=np.full((12,16,3),128,np.uint8),
        depth=np.ones((12,16),np.float32), extras={}) for name in robot.cameras])
snapshot = robot.capture_context(observation, observation_id='synthetic-1')
assert robot.current_vamp_environment is None
base = robot.prepare_vamp_environment(context=snapshot)
eef = snapshot.T_root_eef
relative = np.eye(4)
relative[:3,3] = (base.pointcloud[len(base.pointcloud)//2]-eef[:3,3]) @ eef[:3,:3]
attachment = dict(spheres=np.array([[0,0,0,.02]]), T_eef_object=relative)
held = base.derive(attachment)
assert robot.current_vamp_environment is base
assert len(held.pointcloud) < len(base.pointcloud)
print(base.metrics['operation'], held.metrics['operation'],
      robot.motion_planning.validate(q, context=held.context))
robot.clear_vamp_environment()
```

### `Robot.configuration`

```text
robot.configuration(joints) -> numpy.ndarray
```

`joints` is a complete joint-name mapping or numeric `(D,)` vector in `joint_names` order. Validates finite values, exact keys, and published limits; returns contiguous CPU float32 `(D,)`. Invalid input raises `ValueError`. Reuses bound motion-planning configuration validation, without collision checks.

### `Robot.configuration_from_observation`

```text
robot.configuration_from_observation(joints, *, reference_joints=None) -> ObservedConfiguration
```

Accepts a complete measured-joint mapping or `(D,)` vector. Finite out-of-bounds values are projected inside limits, or use valid reference_joints when exceeded. Returns raw measurements, planning reference, source, and corrections. Only converts values; it neither updates Robot observations nor mutates input/sends commands. See [Motion Planning API](api.md#motionplanningconfiguration_from_observation) for full results, precision, and boundary rules.

### `Robot.camera_poses`

```text
robot.camera_poses(joints, *, T_world_root=None) -> dict[str,numpy.ndarray]
```

| Parameter | Type / shape | Default | Contract |
|---|---|---|---|
| `joints` | CPU ArrayLike `(B,D)` | Required | Complete batch; `(0,D)` allowed; single states still require `(1,D)` |
| `T_world_root` | `(4,4)` / `(B,4,4)` / None | None | Current rigid base-to-world transform; a single matrix broadcasts; None uses configured initial base pose |

Output includes every configured camera, each CPU float64 `(B,4,4)` `T_world_camera`; empty batches retain `(0,4,4)`. Lengths are metres; optical axes are OpenCV X-right/Y-down/Z-forward. All robot-link FK is computed in one batch using the model's PyTorch Kinematics CUDA chain. Mount/base-transform products also run on CUDA and copy to CPU on return. Underlying FK is float32; converting outputs to float64 does not increase solution precision.

Fixed world cameras use `T_world_camera = T_parent_camera`; robot-mounted cameras use `T_world_camera = T_world_root @ T_root_parent(q) @ T_parent_camera`. Native VAMP sphere FK does not expose all links; camera FK uses the GPU full tree, sharing the model chain/lock with motion solving.

Invalid joints/transforms or root-model mismatch raises `ValueError`; missing CUDA raises `RuntimeError`, including empty batches. Underlying model/device errors propagate. No time interpolation occurs; joints and base must correspond to the same sample time.

### `Robot.gripper_root_poses`

```text
robot.gripper_root_poses(joints=None, *, T_world_root=None) -> numpy.ndarray
```

| Parameter | Type / shape | Default | Contract |
|---|---|---|---|
| `joints` | CPU ArrayLike `(B,D)` / None | None | Complete full-robot batch; None uses joints from the latest successful observation_to_rgbd, B=1 |
| `T_world_root` | `(4,4)` / `(B,4,4)` / None | None | **Full-robot** base-to-world transform; explicit joints default to configured initial base; observation snapshots default to their measured base |

Returns CPU float64 `(B,4,4)` `T_world_gripper_root`; empty batches retain `(0,4,4)`.
The target link is read from `robot_config.json.gripper_root_link` and solved on the full-robot CUDA FK chain.
It uses no simulator gripper ground truth and does not substitute EEF pose for gripper-root pose. Output is independent; underlying FK precision is float32.
Shares input rules, model cache, and lock with `camera_poses`; updates neither observation nor attachment.

Missing joints without an observation snapshot raises `RuntimeError`. Non-full-robot root models, missing target links, invalid joint batches/base transforms raise `ValueError`; device/native errors propagate.
For one observation, `robot.gripper_root_poses()[0]` can supply grasping's `T_world_root`; there it means the **independent gripper root**, unlike this method's full-robot base input.

### `Robot.observation_to_rgbd`

```text
robot.observation_to_rgbd(observation, *, observation_id="", reference_joints=None) -> list[roboeden_pointcloud.RGBDImage]
```

The observation input is a synchronized simulator-bridge Observation or an object exposing the same attributes:

| Input attribute | Usage |
|---|---|
| `robot_state.joint_names` / `joint_positions` | Map measured arm joints by name, not fixed array order |
| `robot_state.gripper_joint_positions` | Map measured fingers with cameras configuration `gripper_joint_names`; do not reconstruct from normalized opening |
| `robot_base_pose_world` / `robot_base_link` | Measured base transform; link must match model root |
| `images[].name` | Match configured cameras; subsets allowed; unknown/duplicate names forbidden |
| `images[].rgb` / `depth` | Aligned uint8 `(H,W,3)` RGB and floating `(H,W)` optical-Z depth in metres |
| `images[].extras.pixel_center_offset` | Validate/use when present, otherwise configured value |
| `images[].extras.camera_axes` | Defaults to `opencv`; other axis conventions are rejected |

Computes FK for all configured cameras once, then returns supplied views in observation-image order. Each contains RGB, depth, configured K scaled to actual dimensions, FK-derived `T_world_camera`, and pixel-center offset, ready for `voxelize`. Image-extras K/world camera pose are not used. Bridge observations contain no camera ground truth; even if an input object has such a field, this method ignores it.

Returned RGB/depth arrays retain input references without mutation; calibration/poses are independent arrays.
`configuration_from_observation` creates an independent planning reference; camera/EEF FK uses raw `measured`, never projected/historical references as current geometry. Out-of-bounds measured FK is allowed; `observed_configuration` preserves raw values, reference source, and corrections. After all views validate, the method atomically replaces the current snapshot, copying RGB, depth, calibration, raw/planning full joints, base pose, and EEF pose from the same CUDA FK.
Internal snapshot arrays are read-only and independent of inputs/returned frames; later input mutation does not change them. Only the latest successful observation and its camera subset are retained; failure preserves the previous successful snapshot.
Snapshots serve `mask_to_attachment` and no-argument `gripper_root_poses`; newly created models have no observation. Standalone FK calls do not update snapshots.
Callers must not concurrently modify input arrays/poses during conversion.
Concurrent attachment reads use one complete snapshot acquired at call start. Callers must match masks to that latest observation; cross-frame mask association/implicit time interpolation is unsupported.
Empty images, missing joints, bad shapes, unknown cameras, or base mismatch raise `ValueError`; missing Observation-protocol attributes raise `AttributeError`. Missing CUDA/underlying calculation errors propagate. Invalid depth pixels are filtered later by `voxelize`.

### `Robot.mask_to_attachment`

```text
robot.mask_to_attachment(mask, camera_name, *, voxel_radius=None,
                         max_spheres=None, max_protrusion=None, max_uncovered_gap=None,
                         point_radius=None, config_path=None, context=None) -> dict
```

Extracts the object from a specified camera in explicit context or the latest successful `observation_to_rgbd`, returning an attachment directly usable in planning.

| Parameter | Type / shape | Default | Description / constraints |
|---|---|---|---|
| `mask` | Boolean ArrayLike `(H,W)` | Required | Pixel-aligned to that camera's latest observation; NumPy Boolean masks work directly; uint8 0/255 masks are rejected. |
| `camera_name` | str | Required | Must belong to the latest snapshot's camera subset. |
| `voxel_radius` | Finite positive real / None | None | Initial grid-reference circumsphere radius in metres; None reads `pointcloud.voxel_radius_m`; not a uniform output-sphere radius. |
| `max_spheres` | int / None | None | Output-sphere/candidate-cell budget in `[1,65536]`, rejecting bool; None reads `robot.attachment.max_spheres`, shared default 4096. |
| `max_protrusion` | Finite nonnegative real / None | None | Maximum protrusion in metres; None reads `robot.attachment.max_protrusion_m`, shared default 0.005. |
| `max_uncovered_gap` | Finite positive real / None | None | Independent maximum inward gap in metres; None reads `robot.attachment.max_uncovered_gap_m`, shared default 0.005. Every valid observed point's uncovered distance to the sphere union must be strictly below it; zero/bool rejected. |
| `point_radius` | Finite nonnegative real / None | None | Actual point radius for subsequent self-filtering, metres; None reads motion_planning.point_radius_m (default 0.002 m). Combined with robot filtering margin to constrain gaps; not added to output spheres. |
| `config_path` | str / Path / None | None | Shared TOML configuration; None uses robot package resources; explicit relative paths use the caller's working directory. Reread every call. |

**Returns:** An independent mutable dictionary with exactly two keys:

| Field | Type / shape | Coordinates and meaning |
|---|---|---|
| `spheres` | CPU float32 `(N,4)`, `1 <= N <= max_spheres` | Rows `[x,y,z,r]`, metres, object-local coordinates, strictly positive radii. |
| `T_eef_object` | CPU float32 `(4,4)` | Rigid object-local-to-published-EEF-link transform; no extra tool-orientation correction. |

The object origin is the observed bounding center. CUDA principal-axis alignment uses a right-handed principal frame if it significantly tightens bounding volume; otherwise axes match the model root.
`T_eef_object = inverse(T_root_eef) @ T_root_object`; all transforms come from the same synchronized snapshot.
Success atomically replaces Robot's saved spheres, EEF-relative transform, and `T_world_object = T_world_root @ T_root_eef @ T_eef_object`.
Stored arrays are independent read-only copies. This method's return value and each `robot.attachment` read can be modified independently without affecting internal state.
Failure preserves the existing attachment; another successful generation replaces it. New observations neither clear attachment nor change its generation-time world-pose snapshot.
Grasp success is not verified. Planning still receives `attachment=robot.attachment` explicitly and never implicitly uses Robot's saved state.

To rebuild payload geometry from current observations, update `observation_to_rgbd` or `capture_context` synchronously, generate that frame's target mask, and bind spheres with this method. Higher layers choose perception timing; payload perception timing is controlled by the action contract. Convert same-frame Voxel to root-frame points, then call `filter_self_from_pointcloud` with measured complete joints and attachment. Subsequent IK/planning share this filtered cloud and attachment, avoiding treating payload as a fixed obstacle too. Allowed payload/gripper contact follows robot configuration `attachment_collision.ignore_gripper`; see the [configuration contract](development.md#2-robot-configuration-contract).

**Geometry algorithm and constraints:**

1. Use only positive finite optical-Z depth within the mask; project with saved configured K, pixel-center offset, and FK extrinsics into model-root coordinates.
2. CUDA principal-axis analysis and adaptive grids coarsen resolution to the sphere budget. Each observed cell's mean is its representative, inside the original observed convex hull.
3. CPU SciPy/Qhull handles at most `max_spheres` representatives to build an interior hull; remaining projection, merging, and half-space filtering run on CUDA.
4. Observed-cell centers and interior-hull grid centers form sphere candidates. For center clearance `d`, radius is bounded by `d + max_protrusion`, with numeric margin.
   Since each interior-clearance sphere lies inside the hull, Euclidean protrusion relative to the observed hull is bounded by configuration. Whole-cell circumspheres are not used to bypass protrusion limits.
5. Set `gap_limit = min(max_uncovered_gap, point_radius + self_filter_extra_margin_m)` and require every valid observed point's distance to the sphere union to be strictly below it.
   First derive a linear-complexity distance upper bound from each point's own cell sphere; only inconclusive points compute nearest distance to all spheres in CUDA chunks.
   There is no minimum coverage-fraction parameter or proportional removal of depth points.
6. CUDA chunks compute coverage certificates: every observed cell's sample-bounding sphere and every candidate sphere's full volume must be covered by at least one output sphere expanded by `gap_limit`.
   Compact CPU bitsets perform greedy coverage from two starting strategies, redundant-sphere removal, and two-for-one local replacements, choosing the smaller solution.
   Output is only a candidate subset, preserving protrusion bounds; reduction is heuristic, not globally minimal.
   If single-sphere certificates are too conservative, retain the pointwise-validated candidate model without relaxing gap constraints.
7. Recheck every original valid depth point's nearest gap against the reduced model in CUDA chunks, on every build.

The geometric reference for "object surface" is the **valid observed points' convex hull**, not the complete asset mesh or real invisible surfaces. The representative hull is a subset, so protrusion constraints also hold relative to the observed hull.
Convex hulls do not recover concavities, cup openings, or handle holes. Degenerate/unstable 3D hulls use small spheres at observed-cell centers without inventing invisible thickness.
This volume approximation allows inward error and cannot claim to contain the entire real object. VAMP checks collisions against output spheres.
Neither `max_uncovered_gap` nor `self_filter_extra_margin_m` is added to attachment collision radii. Independent inward-gap and collision-point-radius settings are not automatically linked or changed together.

**Exceptions and boundaries:** Missing saved observations raises `RuntimeError`; unknown cameras, invalid mask type/shape, no valid mask depth, invalid configuration, or unsatisfied geometry/sphere-budget constraints raise `ValueError`.
Missing configuration raises `FileNotFoundError`; TOML/I/O errors propagate; missing CUDA raises `RuntimeError`. Conflicting settings/insufficient budgets never return truncated/out-of-bounds models or change existing snapshots.
Zero protrusion may admit no positive-radius spheres on degenerate surfaces and then fails. Quality failure means this construction/budget did not pass, not proof that no other valid sphere fit exists.
Subsequent filtering must use the same `point_radius`. Regenerate or revalidate attachment after changing point radius or robot filtering margin.
When planning with environment points, set `query_radius_range` to cover robot/object sphere radii according to the [attachment environment contract](api.md).

### `Robot.clear_attachment`

```text
robot.clear_attachment() -> None
```

No parameters. Clears saved spheres/generation-time pose so `robot.attachment` returns None; repeated calls are valid. Leaves current observation, existing return values, and caller-created planning environments unchanged.

### `Robot.visualize_attachment`

```text
robot.visualize_attachment(voxels) -> plotly.graph_objects.Figure
```

| Parameter | Type / shape | Default | Description / constraints |
|---|---|---|---|
| `voxels` | roboeden_pointcloud.VoxelGrid | Required | Original color voxels from `voxelize`, in the same world frame as attachment-generation observations. Callers ensure observation/world-frame consistency. |

**Behavior and returns:** Reuses pointcloud GPU voxel-cube visualization and adds orange sphere meshes at saved generation-time `T_world_object`, returning a Plotly Figure. Preserves all input voxels/colors without self-filtering, downsampling, or geometry changes.
Defaults to a local attachment view; a button switches to the full scene, and legends independently toggle voxels/spheres. Lengths are metres; all axes share equal spatial scale.
Figure construction copies display geometry to CPU; large-scene Figure/HTML size grows with raw voxel count. The function opens no window and writes no files; callers use `figure.show()` / `figure.write_html(path)`.

World pose comes from the generation-time snapshot; later robot motion/observation updates do not move the original-scene overlay. This function neither shows predicted-path attachment poses nor checks current physical hold.

**Exceptions:** Missing saved attachment raises `RuntimeError`; wrong voxel type raises `TypeError`; missing CUDA raises `RuntimeError`. Device, Plotly, and conversion errors propagate; visualization mutates neither Robot nor Voxel.

See [README](../README.md#depth-associated-mask--attachment) for a depth-associated mask example.

See [README](../README.md#simulator-observation--voxel) for a complete simulator example. Voxels use world coordinates; planning converts them to model-root coordinates with `to_pointcloud(..., T_target_world=T_root_world)`, then filters robot/attachment at the acquisition state.

### `Robot.points_to_attachment`

```text
robot.points_to_attachment(points, *, context=None, voxel_radius=None,
                           max_spheres=None, max_protrusion=None,
                           max_uncovered_gap=None, point_radius=None,
                           config_path=None) -> dict
```

Bind a current object point cloud after robot-body filtering. `points` is a
nonempty finite `(N,3)` array in **robot root coordinates**, metres, from the same
observation as `context`. The caller identifies the object using current masks,
merges the views and removes robot-body points. The method does not segment,
filter, infer object identity or reuse previous object membership.

`context=None` uses the latest successful observation snapshot. An explicit
context must belong to this robot. Remaining geometry/configuration parameters
have the same defaults, units and bounds as `mask_to_attachment`: they control
voxel radius, sphere budget, convex-envelope protrusion and inward coverage gap.
The CUDA fitter is shared with `mask_to_attachment`; radii are not shrunk.

Returns the standard `{'spheres': float32 (S,4), 'T_eef_object': float32 (4,4)}`
planning mapping and replaces `robot.attachment` on success, relative to the
snapshot's measured EEF pose. A separate owned copy is stored by the robot.
Failure preserves the previous attachment. Empty, nonfinite or malformed points,
missing/wrong-owner context and invalid fit bounds raise ValueError. CUDA or
resource errors propagate. Degenerate visible surfaces can produce only a thin
observed cover; it is not a guarantee of complete hidden geometry or physical hold.

```python
# robot and snapshot come from the observation workflow above.
# object_points_root must be current, mask-associated, body-filtered (N,3) points.
attachment = robot.points_to_attachment(object_points_root, context=snapshot)
```

### `Robot.get_parameters` / `Robot.load_parameters`

```python
from roboeden_robot import Robot, RobotRegistry
parameters = Robot.load_parameters()  # Profile selected by repository runtime/robot.toml.
robot = RobotRegistry().robot()
parameters = robot.get_parameters()
limits_m = parameters["cameras"]["wrist"]["depth_range_m"]  # Configured optical-Z interval in meters.
```

`Robot.load_parameters(robot_configs=None, robot_id=None, *, camera_config=None) -> dict` is static. Omitted robot identity is derived from repository-root runtime/robot.toml; explicit roots/IDs remain available for model-specific use. Root resolution matches discover; camera_config paths are relative to the selected robot directory and cannot escape it; None uses robot_config.json cameras. Loads only public configuration and validates cameras/gripper mappings; creates no RobotRegistry, loads no native libraries, and starts no CUDA/simulation/inference. It does not establish mechanical feasibility.

`robot.get_parameters() -> dict` deep-copies construction-time parameters without disk reads/state refresh. Both return JSON-serializable schema_version=1 dictionaries; mutating any returned container affects neither Robot nor future returns. Recreate instances after configuration changes. No scene ground truth is returned.

| Returned field | Contract |
|---|---|
| robot_id, root_link, end_effector, gripper_root_link | Public model/link names |
| arm_joint_names, gripper_joint_names | Lists in configured arm/gripper public-observation order, not native internal joint reordering |
| reference_joint_positions | Joint name → initial reference, revolute rad/prismatic m; not current measurements |
| initial_robot_base_pose_world | 4×4 list, T_world_base, translation in m |
| gripper | open / close (joint name → rad or m), sweep (extents/offset in metres, preserving public gripper geometry definitions) |
| cameras | Camera name → parameter dictionary below |
| configuration_fingerprint | SHA256 content identity of main configuration, selected cameras, and gripper description for evidence-memory isolation; not complete mechanical-resource certification or a safety proof |

Each cameras entry has parent_link (world or robot link), width/height (calibration pixel dimensions), K (3×3 pinhole, pixels), T_parent_camera (4×4, OpenCV optical coordinates, translation in metres), pixel_center_offset (0–1), depth_range_m (inclusive `(min,max)` metres, None if absent), depth_kind='optical_z', invalid_depth=0.0. CameraConfig also exposes depth_range_m.

Optional robot_config.json `camera_depth_ranges_m` maps declared camera names to two-element finite nonboolean ranges satisfying `0 < min < max`. Unspecified cameras retain uncropped depth; invalid values still must not create points. Unknown cameras, invalid ranges, identity/calibration/gripper-mapping errors raise ValueError; missing files raise FileNotFoundError; corrupt/missing fields propagate JSON/KeyError. Robot does not remove `(0,0,0)` from raw XYZ: it could be a real world point. Invalidity must be determined before depth backprojection.

Action skills must use these interfaces, not open robot configs directly. Package pointcloud fusion, Robot attachment, grasping backprojection, and segmentation geometry filtering retain only finite positive depth; wholly invalid inputs yield empty clouds/masks, while attachment reports no valid evidence.
