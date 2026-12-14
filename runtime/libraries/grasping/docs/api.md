# Grasping API

Applies to `roboeden-grasping` 0.2.2; public export: `roboeden_grasping.GraspGenerator`. See the [README](../README.md) for examples, the [Algorithm Guide](algorithm.md) for algorithms, and the [Development Guide](development.md) for configuration.

Index: [Construction](#graspgenerator) · [generate](#generate) · [warmup](#warmup) · [visualize](#visualize) · [collision_vertices](#collision_vertices) · [Errors](#errors). Below, H/W are image height/width, D is standalone-gripper joint count, N is returned candidate count, and V is collision-geometry vertex count.

## Data and Coordinate Conventions

- Lengths are in meters; depth is optical Z, not Euclidean camera-to-surface distance. RGB, depth, and mask must be pixel-aligned and undistorted.
- World +Z is vertically upward; gravity is fixed to `[0,0,-1]` without a gravity parameter. Optical camera axes: +X right, +Y down, +Z forward.
- `T_A_B` is a rigid 4×4 matrix transforming B-frame points to A. Callers provide extrinsics, potentially from calibration/FK; simulator ground-truth poses are not read.
- Camera pose, gripper-root pose, and joint positions must belong to one capture. Gripper pose refers to the standalone-gripper URDF root link.
- Output is `T_camera_gripper_root`, not the finger-pad center or EEF link. Local X is the closing axis and +Z the approach direction.
- For different image resolution, scale K's first two rows by `W/config_width`, `H/config_height`, respectively. This requires unchanged field of view and no crop; cropping/zoom requires updated configuration.
- Every generate rereads camera intrinsics and TOML configuration. Gripper model, native libraries, and network model are cached per instance; reconstruct after changing these resources.
- Inputs are not modified in place. Internal geometry uses CUDA; returned poses/scores are independent NumPy float32 arrays, matching motion-planning input form.
- Reuse an instance sequentially, not concurrently. Fallback inference saves/restores NumPy/PyTorch RNG state; do not run concurrently with external tasks relying on global RNG.

## Public API

### `GraspGenerator`

```text
GraspGenerator(robot_id, *, robot_configs=None, config_path=None,
               native_dir=None, network_source=None, network_checkpoints=None,
               camera_config=None)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `robot_id` | str | Required | Published robot ID; selects only its `gripper` model |
| `robot_configs` | str / Path / None | None | Configuration root; None searches `ROBOEDEN_ROBOT_CONFIGS` then the package-source parent directory |
| `config_path` | str / Path / None | None | Shared TOML; None uses installed-package configuration, corresponding to [runtime/libraries/config.toml](../../config.toml) in source installs |
| `camera_config` | str / Path / None | None | Calibration JSON inside the robot directory; relative paths use that directory. None reads robot_config.json's cameras field. Only named-camera intrinsics are read and scaled to input resolution; world poses still come from call arguments. Must match observation camera configuration. Read on every generate; identity mismatch or path escaping the robot directory raises ValueError; file errors propagate |
| `native_dir` | str / Path / None | None | Small posed-collision library directory; defaults to this robot's `grasping_native`; profile still specifies Python model bindings |
| `network_source` | str / Path / None | None | GraspGenX checkout; defaults to `runtime/third_party/GraspGenX` alongside the configuration root |
| `network_checkpoints` | str / Path / None | None | Weight directory containing gen/dis; defaults to `runtime/resources/models/graspgenx/release` alongside the configuration root |

Supports symmetric two-finger grippers closing by translation along root X with a fixed finger-pad midpoint. The profile must contain `grasping.schema_version=1`,
`closing_axis=[1,0,0]`, `approach_axis=[0,0,1]`, named open/close joint positions, and two `pad_collision_names`.
Finger-pad dimensions derive from matching source-URDF collision boxes and FK. Multi-finger, revolute-joint, and asymmetric grippers are outside this adapter contract.

Depth prefiltering reads the file referenced by this robot's `robot_config.json` `graspgenx_config`, using its existing `sweep` fields:

| Native field | Meaning and use |
|---|---|
| `extents_open[0]` | Spacing between finger lines (width), in meters |
| `extents_open[2]` | Finger-line length along +Z (depth), in meters |
| `offset_open` | Sweep center in root coordinates, in meters; X/Y place the outline plane, while Z and depth determine the rear bridge |
| `fingertip_depth` | Fingertip Z in root coordinates, in meters; must match `offset_open[2]+extents_open[2]/2` within 1 µm |

`extents_open` contains three finite positive numbers; `offset_open` contains three finite numbers; `fingertip_depth` is finite.
Finger lines lie on opposite X sides of the sweep center; the rear bridge connects their rear ends to form a U-shaped three-segment outline.
The outline adds no inferred finger thickness; the subsequently published sphere model checks full thickness, palm, and other structures.
Configuration is read during construction; missing/inconsistent fields raise errors, without inference from URDF, meshes, FK, or sphere models.
Reading this JSON loads neither GraspGenX nor weights. When porting robots, maintain their existing sweep description,
preserving this package's X-closing and +Z-approach convention; no extra width/depth fields are needed.

### `generate`

```text
generator.generate(image, mask, camera_name, *, depth, T_world_camera, T_world_root,
                   joints, seed=0, proposal_strategy="lazy", max_candidates=None,
                   max_anchors=None, roll_samples=None) -> (poses, scores)
```

| Parameter | Type / shape | Default | Constraints |
|---|---|---|---|
| `image` | numpy uint8 (H,W,3) | Required | RGB order; algorithm does not use color semantics |
| `depth` | numpy floating-point (H,W) | Required | Metric optical depth; nonfinite/nonpositive values ignored; H/W > 0 |
| `mask` | numpy bool (H,W) | Required | Current target; same shape as depth |
| `camera_name` | str | Required | Configured camera name for this capture; one instance can handle different cameras |
| `T_world_camera` | array-like (4,4) | Required | Capture-time rigid transform from optical camera to world |
| `T_world_root` | array-like (4,4) | Required | Capture-time rigid transform from gripper root to the same world frame |
| `joints` | array-like (D,) / mapping of joint names to values | Required | Finite measured standalone-gripper values at capture; arrays follow gripper_vamp.json kernel_joint_order. Out-of-limit observations are allowed and preserved for self-filtering, not used as commands |
| `seed` | int | 0 | `[0,2**32)`; controls bounded candidate sampling, relaxed-depth sampling, and fallback inference |
| `proposal_strategy` | str | `"lazy"` | `lazy` falls back on demand; `all` computes branches, merges verified results, then jointly ranks/deduplicates |
| `max_candidates` | int / None | None | Positive integer overriding `[grasping].max_candidates` only for this call; omission/None uses configuration. Controls geometry/fallback candidate budgets; network sampling remains `[grasping_network].proposal_count`. Neither a guaranteed return count nor a cross-branch total cap |
| `max_anchors` | int / None | None | Positive integer overriding `[grasping].max_anchors` only for this call; maximum sampled surface anchors for geometry/fallback branches; omission/None uses configuration |
| `roll_samples` | int / None | None | Positive integer overriding `[grasping].roll_samples` only for this call; uniformly sampled rotations around the gripping axis per contact pair; omission/None uses configuration |

**Returns:** `poses (N,4,4)`, `scores (N,)`, NumPy float32, in descending score order.
Returns all filtered, spatially deduplicated candidates within the sampling budget, without extra top-k truncation or selecting an execution candidate.
“All” does not mean exhaustive continuous-pose search. Scores describe local two-pad contact geometry, not success probabilities. Center-of-mass and lever-arm diagnostics do not influence ranking.

**Candidate strategy:** `lazy` tries geometry, visible-backing-plane inference, then GraspGenX, returning when a stage has candidates. Only valid empty results trigger fallback; resource errors propagate. `all` computes branches sequentially, merges verified candidates, then jointly ranks/deduplicates, without a speed guarantee. Invalid strategies raise ValueError.

**Valid empty results:** No valid target depth, insufficient visible contact evidence, or no accepted candidates within the budget returns `(0,4,4)` and `(0,)`.
Missing targets give `diagnostics.reason='insufficient_observation'`. A missing support plane alone does not exit early; insufficient visible surfaces for contact judgments can still return empty, without inventing ground or back surfaces.
Sampling failure does not prove physical infeasibility.

**Boundaries:** Checks only observed clouds and the configured gripper model. Closing checks discrete states and cannot prove unseen-backside collision safety, whole-robot reachability, or real grasp stability. See [Algorithm Guide](algorithm.md) for depth, contact inference, and collision semantics.

**Diagnostics:** After successful completion, `generator.diagnostics` contains `backend` (geometry / free_space_backup / graspgenx_ranked / combined_ranked / none), `returned`,
`point_radius_m`, `voxel_radius_m`, `camera_name`, `camera_K`, scene/target counts before and after self-filtering, camera-frame filtered clouds,
`sampling` (effective `max_candidates`, `max_anchors`, `roll_samples`),
`support_mode` (observed_plane / observed_surface), and `support` estimation status, world plane, bottom height, inlier/angular coverage, residuals, and time.
`stages.free_space_backup` supplies backing-plane fitting and depth-ray evidence. all mode stores `proposal_sources` and `output_sources` under `stages.combined_ranked`. `total_s` includes preprocessing, fitting, generation, and on-demand network initialization, excluding instance construction. Other `stages` fields are internal debugging data, not a stable interface.

### `warmup`

```text
generator.warmup() -> None
```

No arguments. Explicitly loads lazy GraspGenX; repeated calls reuse the same instance's model. Moves initial network-loading cost outside generation without generating candidates or changing `proposal_strategy`. Resource requirements match construction; resource/backend errors propagate. See [Inference Service](../../inference_runtime/README.md) for cross-task reuse.

### `visualize`

```text
generator.visualize(poses, scores, *, depth=None, camera_name=None, mask=None) -> plotly.graph_objects.Figure
```

| Parameter | Type / shape | Default | Meaning |
|---|---|---|---|
| `poses` | numpy / torch Tensor (N,4,4) | Required | Finite camera-frame rigid transforms |
| `scores` | numpy / torch Tensor (N,) | Required | Corresponding finite scores; cannot be omitted or misaligned |
| `depth` | numpy floating-point (H,W) / None | None | Optional scene background; reads intrinsics from named-camera configuration and back-projects directly into the camera frame |
| `camera_name` | str / None | None | Required with depth; omit without depth |
| `mask` | bool (H,W) / None | None | Optional target-only point display; requires depth |

**Returns:** Rotatable, zoomable Plotly Figure, without automatically opening windows or writing files. The caller may use `figure.show()`;
`figure.write_html(path, include_plotlyjs=True)` exports offline HTML.
All grasps display as wireframes based on actual pad dimensions and opening spacing, colored low-score purple to high-score yellow with a numeric color scale.
Hover shows input index/score; grasps are not subsampled. Background points are sampled to at most approximately 20,000 for display efficiency without changing generation/collision data.
Empty candidates display normally. CUDA inputs copy to CPU for Plotly.

### `collision_vertices`

```text
generator.collision_vertices() -> numpy.ndarray  # float32, (2, V, 3), metres
```

No arguments. Returns an independent copy of gripper source collision geometry: first group at configured opening, second at closing.
Each contains convex-hull vertices from every collision element, in the standalone-gripper root frame without obstacle inflation.
Useful for geometric support-plane clearance calculations; these are not sphere-model vertices and perform no collision checking.
Vertices load during generator construction. Reading them neither loads models, starts planning, nor changes caches; modifying the return does not affect the generator.
These states correspond to configured symmetric prismatic-joint endpoints, not FK for arbitrary joint inputs.
For whole-robot EEF-frame geometry, callers must transform gripper-root geometry to EEF using calibration/FK from the same instant.

### Errors

| Error | Typical cause |
|---|---|
| ValueError | Invalid image/mask/pose/joints/configuration; missing/duplicate camera names; mismatched model hash; unsupported gripper structure |
| KeyError | Unpublished robot_id/model; missing required resource-configuration keys |
| FileNotFoundError | Missing configuration, mesh, checkout, or weights |
| RuntimeError | Missing CUDA/precompiled collision library, failed native call, invalid network output, or configuration changed during a call |
| I/O, JSON/TOML, dynamic-library, or upstream errors | Original errors/context are preserved rather than uniformly converted to empty results |

## Composition with Other Packages

`image` is the current RGB array associated with the depth-derived target mask; its bool mask passes directly to `generate`.
Robot's `observation_to_rgbd` returns `RGBDImage`; its `rgb`, `depth`, `T_world_camera` can directly supply corresponding inputs here.
This package still reads intrinsics from configuration. One generator handles cameras by `camera_name`, without constructing a separate model per camera.

This composition function receives an initialized complete `Robot`, a generator, one synchronized bridge observation, and its segmentation mask.
Gripper pose comes from robot FK on the observation snapshot:

```python
def generate_from_observation(robot, generator, observation, mask, camera_name):
    frames = robot.observation_to_rgbd(observation)
    index = next(i for i, image in enumerate(observation.images)
                 if image.name == camera_name)
    frame = frames[index]
    return generator.generate(
        frame.rgb, mask, camera_name,
        depth=frame.depth,
        T_world_camera=frame.T_world_camera,
        T_world_root=robot.gripper_root_poses()[0],
        joints=observation.robot_state.gripper_joint_positions,
    )
```

This example requires bridge gripper-joint order to match the model's kernel_joint_order. If not, pass joints as a joint-name mapping.
Do not update to a different observation frame between observation_to_rgbd and this call.

Input `T_world_root` and `joints` refer to the selected **standalone gripper**, not the full robot's base/joints.
Output poses are NumPy `(N,4,4)` and support batched matrix multiplication. Before whole-robot `motion_planning.ik`, use:

```text
T_robot_eef = inverse(T_world_robot_root)
              @ T_world_camera @ poses @ T_gripper_root_eef
```

The final term is the gripper URDF's fixed root-to-EEF transform; do not equate gripper root with EEF.
Whole-robot planning scenes still use pointcloud's `voxelize → to_pointcloud` followed by
`filter_self_from_pointcloud` at the robot's capture-time state, then reuse within one stage's IK/planning. This package filters only the gripper and cannot replace whole-robot filtering.
Like robot/pointcloud visualization, `visualize` returns a Plotly Figure without opening windows automatically.
