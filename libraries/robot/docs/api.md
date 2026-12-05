# Motion Planning API

| Document property | Value |
|---|---|
| Applicable release | `roboeden-robot 0.1.4` |
| Namespace | `roboeden_robot.motion_planning` |
| Implementation references | [api.py](../src/roboeden_robot/motion_planning/api.py), [config.py](../src/roboeden_robot/config.py), [kinematics.py](../src/roboeden_robot/motion_planning/kinematics.py) |

This document defines the inputs, outputs, and behavior callers can rely on. See the [README](../README.md) for installation and a minimal example, and the [architecture and build guide](development.md) for native builds and model configuration.

## Contents

1. [General conventions](#conventions)
2. [Model discovery and loading](#registry)
3. [Joint configurations and forward kinematics](#fk), [batch IK](#ik), [batch trajectory IK](#ik-track)
4. [Environment inputs and point-cloud filtering](#environment)
5. [State collision checking](#validation)
6. [Path planning](#plan)
7. [Result structures](#results)
8. [Exception conventions](#errors)
9. [Combined examples](#examples)

<a id="conventions"></a>
## 1. General Conventions

### 1.1 Types and Shapes

| Notation | Meaning |
|---|---|
| `ArrayLike` | An object convertible to a NumPy numeric array, such as an `ndarray` or nested numeric list; a descriptive type name used in this document |
| `JointState` | A numeric vector `(D,)` or complete joint dictionary `Mapping[str, float]` |
| `D` | Number of joints in the current model |
| `N` | Number of collision spheres in the current model |
| `B` | Batch size of states or IK targets; may be 0 |
| `K` | Number of path waypoints, at least 1; in trajectory IK, K is the number of targets per group, yielding K+1 waypoints |
| `P` | Number of point-cloud points; may be 0 |
| `S` | Number of external spheres; at least 1 for an attachment |
| `RRTCSettings` | Native planner settings type from the current model's `robot.backend` |

Column order for complete robot joint states must match `robot.joint_names` exactly, including gripper joints. Native IK seeds and solutions use the serial-chain subset `robot.ik_joint_names`; final configurations from the combined IK interface use the complete order. Batch FK accepts `(B,D)` arrays, not lists of joint dictionaries; convert an individual dictionary through `configuration` first.

Numeric inputs must be finite. Joint limits are checked before float32 conversion, accommodating rounding differences between decimal URDF values and native float32 limits. FK, path, and transform numeric outputs are float32; `robot.limits` is float64. Empty batches must explicitly retain a two-dimensional shape, such as `np.empty((0, D))`; `[]` cannot replace a `(0,D)` array.

### 1.2 Units and Frames

- Lengths and prismatic joints use metres; revolute joints use radians.
- Point clouds, environment spheres, FK spheres, and end-effector transforms use the selected model's URDF root frame.
- `T_A_B` transforms coordinates from frame B into frame A: `p_A = T_A_B @ p_B`, using homogeneous column vectors.
- The full robot and standalone gripper each use the root frame defined by their own model. Callers are responsible for conversion from world coordinates.
- Path segments use straight-line interpolation in joint space; the checking-density parameter `resolution` is not a fixed sample count per segment.

### 1.3 Object Provenance and Lifecycle

Environment inputs use NumPy arrays, lists, and dictionaries. Environment and Attachment objects are created internally only, not exposed as public arguments or return objects. Each call creates its environment, reused across tasks and stages in batch planning and tracking. `settings` must come from the current model's backend.

`RobotRegistry` and `MotionPlanning` load snapshots of kinematic model configuration. In contrast, combined IK reads the default gripper state from the release descriptor on every call; see [gripper rules](#ik-gripper). Recreate objects after changing filter compensation; after changing native geometry or joint planning partitions, first restore matching bindings. Planning and validation do not modify input paths, execute robot motion, or automatically filter environment point clouds.

<a id="registry"></a>
## 2. Model Discovery and Loading

`roboeden_robot` provides model discovery, native binding loading, and robot creation; see the [Robot API](robot-api.md) for the complete contract. Obtain the motion interface through `RobotRegistry(...).robot(...).motion_planning`. Below, `robot` refers to that bound `MotionPlanning` object.

### 2.1 `MotionPlanning` Properties

| Property | Type / shape | Description |
|---|---|---|
| `joint_names` | `tuple[str, ...]` | Complete kernel joint order |
| `ik_joint_names` | `tuple[str, ...]` | Active joint order for the GPU end-effector chain; reading initializes CUDA; see [batch IK](#ik) |
| `limits` | float64 `(D,2)` | URDF lower and upper limits for each joint |
| `self_filter_extra_margin_m` | `float` | Global extra self-filter expansion read from configuration |
| `spec` | [ModelSpec](robot-api.md#modelspec) | Model descriptor |
| `registry` | `RobotRegistry` | Registry actually hosting the model |
| `backend` | Native extension module | Creates the current model's `RRTCSettings`; other lower-level types serve internal adapters |
| `native` | Native robot submodule | Current model's lower-level interface |

Callers should treat configuration properties as read-only. `backend` / `native` support lower-level adaptation, build validation, and independent tests; direct calls to their upstream functions are outside the package interface contract below.

<a id="fk"></a>
## 3. Joint Configurations and Forward Kinematics

### 3.1 `MotionPlanning.configuration`

```text
robot.configuration(joints) -> numpy.ndarray
```

| Parameter | Type | Description |
|---|---|---|
| `joints` | `JointState` | Numeric vector or dictionary whose key set matches `joint_names` exactly |

**Returns:** A C-contiguous float32 `(D,)` array in kernel order.

**Exceptions:** Missing or extra joints, incorrect shape, nonfinite values, and limit violations raise `ValueError`. Does not check collisions or add gripper coupling constraints.

### `MotionPlanning.configuration_from_observation`

```text
robot.configuration_from_observation(joints, *, reference_joints=None) -> ObservedConfiguration
```

`joints` is a complete joint mapping or `(D,)` vector, in rad/m according to the model, and must be finite. Finite out-of-limit observations are not rejected based on deviation magnitude: by default, out-of-limit entries are projected to representable boundaries inside the limits, leaving the original observation unchanged. `reference_joints` may supply a complete valid configuration for the same model. If any observed joint is out of limits, the entire reference is used rather than mixing joints from different times; if the observation is already within limits, the current observation is retained. A supplied reference is always validated first through the strict interface.

This function only produces a planning start/seed. It sends no commands, does not establish that the physical robot is at that configuration, and does not establish that a transition from the current actual state to the reference is executable. Callers must restore/connect and validate as needed; planning goals, trajectories, and ordinary `configuration` continue to enforce strict limits.

Returns a frozen `ObservedConfiguration` whose arrays are independent read-only copies:

| Field | Type | Description |
|---|---|---|
| joint_names | tuple[str,...] | Model order |
| measured | float64 `(D,)` | Original measured values |
| configuration | Contiguous float32 `(D,)` | Planning reference within limits |
| boundary_correction | float64 `(D,)` | Reference adjustment; ordinary float32 rounding within limits is excluded; projected/reference-replaced entries equal configuration − measured |
| clamped_joint_names | tuple[str,...] | Joints corrected by projection/reference replacement, in model order |
| reference_source | str | measured / projected / provided_reference |
| adjusted | bool, property | Whether any joints were corrected |

Default projection uses float32 values within the enclosing interval of published and native limits, handling decimal-boundary rounding inward. Nonfinite values, incorrect joint keys/shapes, invalid references, or the absence of a representable configuration raise ValueError. A single ULP is not used as a physical acceptability criterion.

Run from the repository root (native planning requires configured robot resources; GPU FK additionally requires CUDA):

```python
import numpy as np
from roboeden_robot import RobotRegistry

robot = RobotRegistry("resources/robots").robot()
previous = robot.configuration(robot.limits.mean(axis=1))
measured = previous.astype(float)
measured[0] = robot.limits[0, 1] + 0.005  # This joint uses rad, not 5 mm.
state = robot.configuration_from_observation(measured, reference_joints=previous)
assert state.reference_source == "provided_reference"
assert state.measured[0] > robot.limits[0, 1]
np.testing.assert_array_equal(state.configuration, previous)
assert isinstance(robot.motion_planning.validate(state.configuration), bool)
```

### 3.2 Batch FK

```text
robot.fk(joints) -> numpy.ndarray
robot.eefk(joints) -> numpy.ndarray
```

| Parameter | Type / shape | Description |
|---|---|---|
| `joints` | `ArrayLike (B,D)` | One complete state per row; noncontiguous NumPy arrays are supported |

| Interface | Return type / shape | Return shape for empty input `(0,D)` |
|---|---|---|
| `fk` | float32 `(B,N,4)` | `(0,N,4)` |
| `eefk` | float32 `(B,4,4)` | `(0,4,4)` |

**Behavior:** After validating the complete batch, maps joints by name into PyTorch Kinematics full-tree order and computes the batch using `forward_kinematics_tensor` on `cuda:0`. `eefk` extracts transforms for the published end effector; `fk` transforms local collision spheres in batches using GPU link transforms. Returns independent, writable CPU NumPy arrays in input-state order; this is not an autodifferentiation interface. All outputs are stored in memory, so callers may batch inputs as needed.

Each `MotionPlanning` lazily loads and caches the GPU model. The first sphere FK call uses three deterministic probe states to match sphere JSON order to VAMP sphere order and verifies the match against VAMP single-state FK; subsequent batches do not call VAMP per state. This matching is a model-adaptation step; all batch FK kinematics are computed on the GPU. Initial EEF FK/IK does not establish sphere-order matching.

Batch FK requires CUDA. Floating-point calculations across backends are not guaranteed to be bitwise identical; current Panda regression comparisons use absolute tolerance `3e-6`.

**Exceptions:** Non-two-dimensional input, incorrect column count, nonfinite values, or joint-limit violations raise `ValueError`; row-validation failure messages include the row index. A single state must be written as `(1,D)`. Missing CUDA raises `RuntimeError`, including for empty batches; changed model files or failed sphere-order comparisons raise `ValueError`. Lower-level PyTorch, URDF parsing, and CUDA out-of-memory exceptions propagate unchanged.

<a id="ik"></a>
<a id="ik-collision"></a>
### 3.3 `MotionPlanning.ik`

```text
robot.ik_joint_names -> tuple[str, ...]
robot.ik(target_poses, *, gripper=None, reference_joints=None,
    retry_configs=None, num_retries=32, num_solutions=None, joint_limits=None, solver_options=None,
    pointcloud=None, point_radius=None, spheres=None, attachment=None,
    query_radius_range=None, config_path=None, context=None) -> CollisionIKResult
```

Calls PyTorch Kinematics 0.10.0 native batch IK on `cuda:0` in float32, fills complete joint configurations, then performs one CPU SIMD collision check on converged candidates that satisfy limits. Self-collision is checked even without a point cloud or attachment. Does not rank or deduplicate candidates, or add solutions to fill a shortfall.

`A = len(robot.ik_joint_names)` is the number of active joints from the root link to the published end effector and may be smaller than the full model's `D`. Reading this property initializes the GPU adapter. The current full Panda has `A=7`, excluding both fingers; the standalone gripper's end effector is on a fixed chain with `A=0`, so FK is available but `ik` raises an error. Final solutions use full `joint_names` order; the default gripper state is the published maximum-open state, and `reference_joints` supplies other non-chain joints.

| Parameter | Type / shape | Default | Description / constraints |
|---|---|---|---|
| `target_poses` | ArrayLike `(B,4,4)` | Required | `T_root_eef`, metres; finite rigid transforms with SO(3) rotations; no automatic world-coordinate conversion; even a single target requires a batch axis |
| `retry_configs` | ArrayLike `(R,A)` / `(B,R,A)` / None | None | Seeds in `ik_joint_names` order; shared across targets when two-dimensional, per-target when three-dimensional; R>0, finite, within this call's limits; only these seeds are used when supplied |
| `num_retries` | int | 32 | Positive integer; lower bound on random seeds per target; see actual budget below |
| `num_solutions` | int / None | None | Positive integer limiting the total returned solutions across the target batch; None returns all valid attempts |
| `joint_limits` | ArrayLike `(A,2)` / None | None | `[lower,upper]` in IK joint order; published limits by default; may only tighten limits, allows equal bounds; shared across the batch |
| `solver_options` | Mapping / None | None | Native keyword arguments listed below; unspecified entries use native defaults from the pinned version; unknown keys raise an error |
| `gripper` | Mapping[str,float] / None | None | Complete gripper joint state; defaults to maximum-open values from the release configuration |
| `reference_joints` | JointState / `(B,D)` / None | None | Fills non-IK, non-gripper joints; a single state broadcasts; gripper values are still overridden by this call's gripper state; not used as IK seeds |
| `pointcloud` | ArrayLike `(P,3)` / None | None | Obstacle point cloud with robot and held-object observations filtered out; no point-cloud obstacles when omitted |
| `point_radius` | float / None | None | None reads the independent collision-point sphere radius (currently 0.002 m); explicit values are nonnegative, without added self-filter compensation |
| `spheres` | ArrayLike `(S,4)` / None | None | Additional sphere obstacles in the root frame |
| `attachment` | Mapping / None | None | Held-object data with `spheres` and `T_eef_object`; see [environment inputs](#environment) |
| `query_radius_range` | tuple[float,float] / None | None | CAPT query-radius range; required when both point cloud and attachment are supplied |
| `config_path` | str / Path / None | None | Shared TOML; resolves the independent collision-point sphere radius; explicit point_radius takes precedence |

**Counts and selection:** With no supplied seeds, let B be the number of input targets. `num_solutions=None` uses `num_retries` seeds per target; otherwise each target uses `R=max(num_retries, ceil(4*num_solutions/max(B,1)))` seeds. The native solver samples uniformly within joint limits without changing target end-effector poses. After collision checks on all eligible candidates, uniformly select at most `num_solutions` from the entire valid pool, randomly and without replacement; return all if fewer are available. There are no target priorities or per-target quotas. Explicit `retry_configs` are not supplemented with random seeds. A finite seed budget does not guarantee the requested count; results are not geometrically deduplicated.

<a id="ik-gripper"></a>
**Gripper and complete states:**

The gripper joint set comes from the same robot's published gripper model. When `gripper` is omitted, every call reads the `graspgenx_config` reference from `robot_config.json`, then reads its `open` state; it does not infer opening directions from individual upper joint limits. Missing default states raise an explicit error; a state may be supplied explicitly instead.

Current Panda default:

`{"gripper0_finger_joint1": 0.04, "gripper0_finger_joint2": -0.04}`

An explicit state must include every gripper joint and no other joints, with finite values within limits. This parameter represents joint positions, not a scalar opening width or ratio. Even when `reference_joints` is supplied, its gripper values are overridden by explicit `gripper` values or the default maximum-open values; IK chain joints are overridden by the solution. Other joints retain the reference state.

Default opening suits calls without special gripper requirements. When holding an object, callers should explicitly supply the actual gripper state and the correct environment attachment. If the published end-effector chain itself contains gripper joints, this combined interface explicitly rejects it to avoid conflicting “fixed gripper” and “solve gripper joints” overrides.

**Point-cloud prerequisite:** As with `plan_trajectory`, before supplying a point cloud, call `filter_self_from_pointcloud` using the complete joint state at capture time. When holding an object, supply the observation-time `attachment` to filtering to remove held-object observations as well. Do not filter using candidate IK states. `ik` does not filter again internally; filtering is unnecessary when no point cloud is supplied.

Inputs are CPU ArrayLike objects; this interface does not accept CUDA Tensors. GPU results are copied to the CPU before return. Each `MotionPlanning` reuses its GPU chain, with a new native solver created for every IK call; limits are restored on completion or exception. GPU methods for the same model are serialized with the existing model lock. Random sampling uses the PyTorch RNG. For reproducibility, set `torch.manual_seed(...)` before calling and coordinate concurrent users of the shared RNG yourself.

**Native options:** Preserve the upstream spelling `regularlization`. Defaults below are for PyTorch Kinematics 0.10.0.

| Option | Default | Type / meaning |
|---|---|---|
| `max_iterations` | 50 | Positive integer, iteration limit |
| `pos_tolerance` / `rot_tolerance` | 0.001 / 0.01 | Positive numbers, convergence tolerances for position in metres / rotation in radians |
| `lr` | 1.0 | Positive number, iteration step size |
| `regularlization` | 1e-9 | Positive number, fixed regularization term |
| `lm_damping` | 0.1 | Nonnegative number, error-dependent damping |
| `position_weight` / `orientation_weight` | 1.0 / 1.0 | Nonnegative numbers, at least one positive; optimization weights do not replace convergence tolerances |
| `line_search` | None | Native `LineSearch` object, such as `pk.BacktrackingLineSearch()`; passed through directly |
| `debug` | False | bool, native debugging behavior |
| `early_stopping_any_converged` | False | bool, whether to stop a target early once one seed converges |
| `early_stopping_no_improvement` | 'any' | Native None / 'any' / 'all' / float-ratio policy, interpreted by the native implementation |
| `early_stopping_no_improvement_patience` | 2 | Positive integer, iterations to wait without improvement |
| `enforce_joint_limits` | True | bool, native post-solve limit handling; disabling it does not guarantee solutions within limits |
| `num_limit_refinement_iterations` | 10 | Positive integer, limit-refinement iteration budget |
| `clamp_to_limits` | False | bool, whether to clamp to joint limits each step; recommended for fixed joints |
| `use_compile` | False | bool, native `torch.compile` internal computation kernels; initial compilation overhead is independent of whether CUDA is enabled |

This interface does not accept generic `constraints`, a CPU device, other IK algorithms, or custom samplers. GPU execution is always enabled; `use_compile=False` still solves on the GPU. When `line_search` is specified, the supplied native object determines its computation behavior. Call separately when different targets require different limits/weights.

**Returns:** `CollisionIKResult`, containing complete `(B,R,D)` configurations, raw attempts, and collision diagnostics. Obtain valid solutions with `valid_solutions` or inspect `valid`. See [CollisionIKResult](#collision-ik-result) for the field contract.

No valid solutions is a normal result; budget exhaustion is not proof of unreachability. Empty targets must have shape `(0,4,4)`, yielding final `solutions` of `(0,R,D)`, raw `ik.solutions` of `(0,R,A)`, masks of `(0,R)`, and 0 native iterations. GPU, scene, model, inputs, and options are still checked. Valid configurations have passed collision checks, but paths to reach them must still be planned.

**Exceptions:** Invalid transforms, seed/limit shapes or values, unknown options, no active end-effector joints, nonpositive budgets, and similar errors raise `ValueError`; missing CUDA raises `RuntimeError`. Native option type errors and internal PyTorch/CUDA/JIT/line-search exceptions propagate unchanged. Shared configuration files are not modified. This interface does not generate output files, start MCPs, or execute robot actions.

Only converged, finite, limit-valid complete configurations are compacted into contiguous float32 `(C,D)` and sent once to native SIMD checking in target/seed order, then masks are restored; the query is skipped when C=0. All candidates share the same environment. Checker failures propagate; missing SIMD bindings raise `NotImplementedError`, without per-state fallback or disabling collision checking. See the full [combined solving example](#example-planning).

<a id="ik-track"></a>
### 3.4 `MotionPlanning.ik_track`

```text
robot.ik_track(target_poses, start, *, num_solutions=None, num_retries=32,
    retry_configs=None, max_joint_step=0.25, joint_limits=None, solver_options=None,
    filtered_pointcloud=None, point_radius=None, spheres=None, attachment=None,
    query_radius_range=None, config_path=None, context=None) -> IKTrackResult
```

`target_poses` has shape `(B,K,4,4)`: B equally acceptable end-effector target sequences, each with K targets to pass through in order. K must be positive, and all groups must have the same length; retain the batch axis even for one sequence. `start` is a shared complete joint state or one state per group. Output trajectories contain the start and joint states corresponding to all K targets, totaling K+1 waypoints.

Each group starts R candidate branches. The first solve uses multiple seeds; at each later step, all surviving branches are combined into one CUDA IK call, each warm-started with its previous joint state. Complete configurations undergo one compact SIMD state check, then connection segments for all eligible branches at that step are combined into one native SIMD check; lanes can handle samples from different trajectories and connection segments. Start, waypoint, and segment-interior checks share one SIMD environment snapshot for the call; point-cloud trees and attachments are not copied per branch. Time steps still advance sequentially to preserve warm-start dependencies.

Gripper joints and other joints outside `ik_joint_names` retain each group's start values throughout. The connection from the start to the first target is also checked for joint-step limits and segment-interior collisions. Failed branches stop immediately without affecting other branches or skipping targets to continue solving.

| Parameter | Type / shape | Default | Description and constraints |
|---|---|---|---|
| `target_poses` | CPU ArrayLike `(B,K,4,4)` | Required | Root-frame rigid transforms `T_root_eef`; K>0, B may be zero |
| `start` | JointState / `(B,D)` | Required | A complete joint dictionary or `(D,)` vector broadcasts to all groups; a two-dimensional input has one row per group |
| `num_solutions` | int / None | None | Maximum complete trajectories returned across the entire batch; positive integer or None |
| `num_retries` | int | 32 | Positive integer, lower bound on random candidate branches per group |
| `retry_configs` | `(R,A)` / `(B,R,A)` / None | None | IK seeds for the first target, in `ik_joint_names` order; shared when two-dimensional, per-group when three-dimensional, R>0; explicit seeds are not supplemented with random ones |
| `max_joint_step` | float / `(A,)` | 0.25 | Maximum absolute change of each IK joint in each connection, strictly positive and finite; scalar broadcasts; radians for revolute joints, metres for prismatic joints |
| `joint_limits` | `(A,2)` / None | None | IK limits shared by the batch, only tightening published limits; IK joints in every start must also satisfy these limits |
| `solver_options` | Mapping / None | None | Same native options and defaults as [ik](#ik) |
| `filtered_pointcloud` | `(P,3)` / None | None | Obstacle point cloud with robot and attachment observations already filtered out; None means no point-cloud obstacles |
| `point_radius` | float / None | None | None reads the independent collision-point sphere radius (currently 0.002 m); explicit values are nonnegative, without added self-filter compensation |
| `spheres` | `(S,4)` / None | None | Root-frame sphere obstacles with elements `[x,y,z,r]` |
| `attachment` | Mapping / None | None | Held-object `spheres` in the object frame and `T_eef_object`; shared by the batch |
| `query_radius_range` | tuple[float,float] / None | None | Required when both point cloud and attachment are supplied; must cover all collision-sphere radii of both |
| `config_path` | str / Path / None | None | Shared TOML; reads motion_planning.point_radius_m when point_radius is omitted |

D is the complete joint count and A is the IK joint count. Finite values, shapes, limits, frames, and attachment format follow [general conventions](#conventions) and the [environment contract](#environment). Inputs and outputs are CPU data; IK computes on `cuda:0` in float32, without CPU fallback.

**Counts, randomization, and selection:**

Without explicit seeds, candidate count per group is:

```text
num_solutions=None: R = num_retries
num_solutions=N:    R = max(num_retries, ceil(4*N/max(B,1)))
```

Each group's first seed uses its own start IK joints. Other seeds are sampled uniformly with CUDA random numbers from the intersection of start `±max_joint_step` and this call's joint limits. Target end-effector poses and actual starts are unchanged. Later steps only warm-start from each branch's previous solution, without new global random sampling or backtracking to replace earlier solutions.

After tracking the entire batch, all complete collision-free branches form one candidate pool. If more than N exist, select N randomly without replacement; if fewer exist, return all. No per-group quotas or input-order priorities are assigned. Every valid candidate has the same selection probability; a group with more feasible candidates may contribute more final outputs. Outputs are ordered by source index solely to map back to inputs, not to indicate priority.

Explicit seeds replace the random pool; `num_solutions=None` does not trim the count. Random sampling and result selection use the PyTorch RNG, configurable with `torch.manual_seed(...)` before calling. No geometric deduplication is guaranteed; different seeds may yield identical or very similar trajectories. The finite candidate pool and local continuation strategy neither guarantee the requested count nor prove the absence of other feasible solutions.

**Point clouds and returns:** Before supplying a point cloud, filter robot and attachment observations at the observed state according to the [stage PCD contract](#environment). Self-collision is checked even without an external environment. Different starts represent alternative planning states in the same scene; they do not justify sharing an incorrectly filtered state across different observations. Returns [IKTrackResult](#ik-track-result).

Empty batches must explicitly have shape `(0,K,4,4)`; input contracts, CUDA, model, starts, scene, and native solver options are still checked. K=0 is invalid. `ValueError` indicates incorrect input shape, rigid transforms, limits, step size, or scene data; missing SIMD bindings raise `NotImplementedError`, and unavailable CUDA raises `RuntimeError`. Native solver, checking, I/O, and device errors propagate unchanged rather than becoming ordinary tracking failures.

**Trajectory boundary:** Outputs are geometric joint waypoints connected by straight lines in joint space. Collision conclusions depend on model geometry and VAMP's compiled checking resolution, not an analytic proof of continuous collision freedom. Target poses satisfy native solver tolerances, but end-effector motion between targets need not follow any specified Cartesian curve. The interface does not perform RRTC detours, path simplification, time parameterization, or dynamics validation.

<a id="environment"></a>
## 4. Environment Inputs and Point-Cloud Filtering

### 4.1 Environment Data Contract

`ik`, `ik_track`, `validate`, `plan_trajectory`, and `filter_self_from_pointcloud` construct VAMP environments and attachments through fixed package interfaces. IK, track, validate, and plan also accept explicit contexts returned by `prepare_context`; see the [context API](contexts.md). Callers supply data only, without creating or passing native Environment / Attachment objects. `pointcloud=None` for `ik` and `validate`, or `filtered_pointcloud=None` for `ik_track`, means no point-cloud obstacles; self-collision is still checked when all external geometry is omitted.

| Input | Type / shape | Constraints |
|---|---|---|
| `pointcloud` / `filtered_pointcloud` | ArrayLike `(P,3)` | Finite root-frame points, with robot and held-object observations filtered out before calling |
| `point_radius` | float / None | None reads the independent collision-point sphere radius; explicit values are finite and nonnegative, in metres |
| `spheres` | ArrayLike `(S,4)` / None | Root-frame `[x,y,z,r]` with positive radii; used by `ik` / `ik_track` / `validate` |
| `attachment` | Mapping / None | Must contain exactly two keys: `spheres` and `T_eef_object` |
| `attachment["spheres"]` | ArrayLike `(S,4)` | Object-frame spheres, S≥1, with strictly positive radii |
| `attachment["T_eef_object"]` | ArrayLike `(4,4)` | Finite rigid transform from object frame to end-effector frame |
| `query_radius_range` | tuple[float,float] / None | CAPT query-sphere radius range `(rmin,rmax)` |

Without an attachment, the query-radius range defaults to the robot sphere-radius range. When both point cloud and attachment are supplied, even an empty point cloud requires an explicit range covering all robot and held-object sphere radii. The library checks positivity, order, and coverage of the robot range; callers are responsible for held-object sphere coverage. Without a point cloud, this range is neither used nor validated.

**Stage PCD contract:** First convert voxels through `to_pointcloud` to an uncolored point cloud in the model root frame, then call `filter_self_from_pointcloud` using complete measured capture-time joints and attachment. A stage's `ik`, `ik_track`, `validate`, and `plan_trajectory` all use this same filtered PCD and associated radius, without refiltering by candidate or future states. Create a new stage point cloud when observations, environment/frame, or attachment definitions change. Callers manage reuse; the package has no hidden cache. See the [point-cloud package contract](../../pointcloud/README.md#stage-point-clouds-for-motion-planning).

Invalid geometry, transforms, or ranges raise `ValueError`. Convex polyhedra, meshes, and point clouds cannot be used directly as attachments, and dynamic contact exemptions are not provided; collision pairs and fixed exclusions follow the published model. Input data is not modified.

### 4.2 `MotionPlanning.filter_self_from_pointcloud`

```text
robot.filter_self_from_pointcloud(points, observed_joints, *,
                                 point_radius=None, attachment=None, config_path=None,
                                 return_indices=False) -> numpy.ndarray
```

| Parameter | Type / shape | Default | Description |
|---|---|---|---|
| `points` | `ArrayLike (P,3)` | Required | Observed point cloud in the root frame |
| `observed_joints` | `JointState` | Required | Complete joint state when the point cloud was captured |
| `point_radius` | float / None | None | Base filter expansion; None reads the independent collision-point sphere radius (currently 0.002 m); explicit values are finite and nonnegative, in metres |
| `attachment` | Mapping / None | `None` | Observation-time held-object `spheres` and `T_eef_object`, with the same data contract as planning; omitting it filters only the robot |
| `config_path` | str / Path / None | None | Shared TOML; None uses the package configuration resource |
| `return_indices` | bool | False | True returns int64 row indices `(M,)` of retained points in the original input |

**Returns:** A float32 `(M,3)` array of retained points, or `(0,3)` when none remain. Preserves input order and duplicates among retained points without modifying input. `return_indices=True` returns the corresponding row indices, with `(0,)` for an empty result; no classification statistics are returned.

**Filter radius:** The actual expansion passed to native filtering is `point_radius + self_filter_extra_margin_m`. Robot and attachment spheres use the same expansion. Configuration compensation applies only to observation filtering, without changing FK spheres, attachment radii, or planning collision clearance; compensation still applies when base expansion is zero.

`observed_joints` is a measured state and need only be finite and representable as float32; it may exceed planning limits. It is used for current-geometry filtering, not to generate valid control commands.

**Behavior:** Without an attachment, removes robot observations; with one, also removes observations covered by held-object spheres. Internally uses VAMP native end-effector FK and `Attachment.set_ee_pose` to locate held-object spheres with `T_root_eef(observed_joints) @ T_eef_object`, then supplies them as sphere geometry in the filter environment to the native filter. It does not perform Python point-to-sphere distance filtering. The native layer may build a temporary CAPT for sphere centers, using conservative SIMD broad-phase filtering followed by exact checks. Filtering requires neither CUDA nor caller-supplied indices or `query_radius_range`.

**Boundary:** Coverage is determined by the released robot sphere model, caller-provided held-object spheres, and expansion. The native filter does not estimate spheres from attachment meshes or distinguish real obstacle points that fall within the covered region. Empty point clouds return `(0,3)`, but joints, radius, and attachment are still validated.

**Exceptions:** Invalid point clouds, joints, radii, or attachments raise `ValueError`; lower-level native call errors propagate unchanged. Filter using capture-time states, not future path states that would remove obstacle points.

<a id="validation"></a>
## 5. State Collision Checking

### `MotionPlanning.validate`

```text
robot.validate(joints, *, pointcloud=None, point_radius=None, spheres=None,
               attachment=None, query_radius_range=None, config_path=None, context=None) -> bool | numpy.ndarray
```

`joints` is a required complete JointState or `(B,D)` array; all remaining parameters are [environment data](#environment), with defaults shown in the signature. Each call internally creates one environment shared by all candidates; the native batch call converts it once more into a SIMD environment. When a point cloud is supplied, each public call builds its CAPT tree.

**Returns:** A dictionary or `(D,)` input returns a Python bool; `(B,D)` returns a bool `(B,)` NumPy array. B=1 still returns an array, and explicit `(0,D)` returns an empty array. True means pass and False means collision. Input order is preserved and input is not modified.

**Implementation:** Batch checks parallelize across configurations using CPU SIMD, with 8 configurations per AVX2 group. Only individual states are checked, not motion between adjacent rows. Public environment parameters support point clouds, sphere obstacles, and sphere-set attachments; see [VAMP SIMD checking](vamp.md#simd-collision) for lower-level native support. Self-collision is still checked without an external environment.

**Exceptions:** Incorrect shapes, joint limits, nonfinite values, or environment data raise `ValueError`; loaded bindings without SIMD batch capability raise `NotImplementedError`, without fallback to per-state loops. The package layer always checks joint limits. A single FK state must still be supplied to batch FK as `(1,D)`; the scalar overload here applies only to collision checking.

### `MotionPlanning.validate_observed_motion`

```text
mp.validate_observed_motion(measured, goal, *, context) -> bool
```

Checks a straight joint-space connection from a measured start to a valid goal, including both endpoints and native discrete samples. True means collision-free and False means collision. `measured` and `goal` are complete joint-name mappings or `(D,)` vectors ordered by `mp.joint_names`, in rad for rotation and m for translation. measured may exceed limits, while goal must be valid; inputs are not modified. Only native computation converts to float32, without overwriting original measurements. Required `context` belongs to the same mp and retains its environment and attachment policy.

Incorrect shapes, missing joints, nonfinite values, values unrepresentable in float32, out-of-limit goals, or incorrect context ownership raise `ValueError`. This interface does not relax command limits, execute recovery, or guarantee control speed or continuous collision safety. Callers check speed, observe again after execution, and rebuild context when scenes change. Ordinary planning and `validate_motions` still enforce limits strictly at both ends.

### `MotionPlanning.validate_motions`

```text
mp.validate_motions(starts, goals, *, context, check_starts=True) -> numpy.ndarray
```

Batch-checks straight-line joint motions in the same static context; does not execute motion or modify inputs.

| Parameter | Type / shape | Default | Description |
|---|---|---|---|
| `starts` | Finite array `(B,D)` | Required | Complete joint order `mp.joint_names`, rad for revolute joints and m for prismatic joints |
| `goals` | Finite array `(B,D)` | Required | Same shape as starts; each row corresponds to one motion |
| `context` | `PlanningContext` | Required | Result of `prepare_context` from the same mp, determining environment and attachment |
| `check_starts` | bool | `True` | By default, checks starts in one batch, then eligible motions in one native batch; False omits start checking |

Returns a bool `(B,)` array in unchanged order: True means pass, False means collision; `(0,D)` returns an empty array.
Native SIMD motion sampling includes the goal but excludes the start. The current model's density is 32, with samples based on joint-space distance and aligned to SIMD width;
this is not 32 mm or Cartesian spacing and provides no continuous-collision guarantee. `check_starts=False` requires each start to have already been certified,
or to be the endpoint of another segment within the same whole-chain acceptance decision. A single segment returning True cannot certify an unchecked start.
The package layer checks finite values and public joint limits before calling native code. A context without an attachment checks only the robot;
it does not implicitly read an attachment stored on Robot. The built environment is reused without rebuilding its tree.

Incorrect shapes, nonfinite values, out-of-limit joints, or incorrect owners raise `ValueError`; non-bool check_starts raises `TypeError`; native exceptions propagate unchanged.
See the [context interface](contexts.md) for static-geometry and ownership constraints.

Run the following from the repository root using the existing released Panda native model:

```python
from roboeden_robot import RobotRegistry
mp = RobotRegistry("resources/robots").robot().motion_planning
q = mp.configuration(mp.limits.mean(axis=1))
context = mp.prepare_context()  # Self-collision; no external obstacles or attachment.
valid = mp.validate_motions([q], [q], context=context)
print(valid.tolist())
```

<a id="plan"></a>
## 6. Complete Path Planning

Planning exposes only `plan_trajectory`; even a single target uses a `(1,D)` goal array. Raw search and per-segment diagnostic reports are internal implementation details; use `validate_motions` for independent batch motion checking.

### 6.1 `RRTCSettings`

Create with `robot.backend.RRTCSettings()`. Defaults below come from the repository's current upstream bindings; floating-point fields may display float32-rounded values when read.

| Field | Type | Default | Meaning / package constraints |
|---|---|---|---|
| `range` | `float` | `2.0` | Search extension step, finite and `> 0` |
| `dynamic_domain` | `bool` | `True` | Enables the native dynamic-domain strategy |
| `radius` | `float` | `4.0` | Dynamic-domain radius, finite and `> 0` |
| `alpha` | `float` | `0.0001` | Dynamic-domain adjustment parameter, finite and `>= 0` |
| `min_radius` | `float` | `1.0` | Minimum dynamic-domain radius, finite and `> 0` |
| `balance` | `bool` | `True` | Enables the native tree-balancing strategy |
| `tree_ratio` | `float` | `1.0` | Tree-balancing ratio parameter, finite and `> 0` |
| `max_iterations` | Nonnegative integer | `100000` | Native search iteration limit; direct-connection checking is still possible at 0 |
| `max_samples` | Nonnegative integer | `100000` | Native sample-storage budget; this package requires `>= 2` |
| `start_tree_first` | `bool` | `True` | Native search initial-tree selection parameter |

These parameters follow native joint-space metrics, not metre-based obstacle clearances in world coordinates. `time_limit` supplies the shared time budget; collision-checking resolution is set by the model build.

<a id="plan-trajectory"></a>
### 6.2 `MotionPlanning.plan_trajectory`

```text
robot.plan_trajectory(start, goals, *, time_limit, filtered_pointcloud=None,
    point_radius=None, attachment=None, query_radius_range=None,
    lock_joints=None, settings=None, config_path=None, context=None) -> PlanResult
```

One start and multiple equally acceptable goal configurations share a single search deadline. Each task has independent bidirectional trees; the native scheduler places motion samples from different tasks into different SIMD lanes instead of calling single-task RRTC separately for each goal in Python. Returns all successful paths found within the search budget, at most one per input goal, then performs native simplification, densification, and final validation. Simplification uses native default `SimplifySettings`: `SHORTCUT` and `BSPLINE` operations, at most 5 rounds, and internal pre-interpolation parameter 0. Shared configuration controls output densification density.

| Parameter | Type / shape | Default | Description |
|---|---|---|---|
| `start` | JointState | Required | Complete start joint configuration |
| `goals` | ArrayLike `(B,D)` | Required | Complete goal joint configurations; `ik(...).valid_solutions` can be used directly; explicit empty batches `(0,D)` are valid |
| `time_limit` | float | Required | Positive finite seconds, native search budget shared across the batch |
| `filtered_pointcloud` | ArrayLike `(P,3)` | Required | Point cloud with robot and held-object observations filtered out; supply `(0,3)` for no points; None is not accepted |
| `point_radius` | float / None | None | None reads the independent collision-point sphere radius (currently 0.002 m); explicit values are nonnegative |
| `attachment` | Mapping / None | None | Same held-object data as IK and filtering |
| `query_radius_range` | tuple[float,float] / None | None | With an attachment, must explicitly cover robot and held-object sphere radii |
| `lock_joints` | Sequence[str] / None | None | Any joint-name sequence, fixed at start values; corresponding values must match in every goal; empty means no locking; all joints may be locked |
| `settings` | RRTCSettings / None | None | Per-goal iteration/sample limits and native search settings |
| `config_path` | str / Path / None | None | Shared TOML, including interpolation density and independent collision-point sphere radius |

**Timing:** `time_limit` is a cooperative search limit including native endpoint and direct-connection checks, but excluding point-cloud tree construction, SIMD environment snapshot creation, postprocessing, and final validation. A native operation cannot be preempted mid-call, so this is not a hard real-time return bound. `search_nanoseconds` records actual native search time with the reused environment; `total_nanoseconds` includes initialization and postprocessing in this Python call. See [VAMP scheduling and time budgets](vamp.md#rrtc-scheduling) for scheduling, native geometry support, and time-limit granularity.

Search, simplification, and final validation reuse the same internal SIMD environment snapshot. Final validation first batch-checks waypoints from all paths, then combines connection segments between eligible endpoints across trajectories for checking. Each segment uses model-compiled sampling density and VAMP `validate_vector` floating-point sample order, without reducing sampling or changing attachment collision pairs. A failed segment affects only its own path.

**Behavior and failures:** All goals are randomly permuted and scheduled round-robin, without fixed input-order priority. Out-of-limit, malformed, or nonfinite inputs raise ValueError at the package boundary; colliding starts/goals, search timeouts, and budget exhaustion return per-goal statuses. Joint locking, environment operations, and postprocessing use the same model lock. After restoring locked coordinates, simplified results undergo final validation. Failed endpoints or collision checks trigger fallback to the unsimplified raw path, which is densified and validated again. If both fail, only that goal is marked `postprocessing_failed`, and other goals continue. Incorrect endpoints or changed locked joints returned by the native planner are internal faults raising RuntimeError; lower-level exceptions propagate unchanged. Missing batch-planning bindings raise NotImplementedError and require explicit rebuilding. This process does not initialize CUDA.

### 6.3 Arbitrary Joint Locking

`lock_joints` accepts a sequence of joint names, taking fixed values from `start`; output metadata follows `joint_names` order. None or an empty sequence means no locking. Single joints, grippers, arm subsets, mixed subsets, and all joints are supported. Unknown or duplicate names, strings, dictionaries, and non-string entries raise ValueError. After float32 conversion, every goal's locked values must exactly match the start; otherwise the entire call rejects the input.

Batch RRTC operates in full model space, overwriting locked dimensions of each random sample with start values, so search nodes and connections always satisfy constraints. Fixed dimensions have zero differences, so joint-space distances include only active dimensions. Models need not be compiled for each locking combination. If goals come from IK, callers must use `joint_limits` or other constraints to ensure those solutions satisfy the same locked values; planning does not alter goals to enforce locks. The full robot and attachment always participate in collision checking. Native postprocessing runs in the full model; output locked coordinates are restored exactly to start values, then the entire final path is revalidated. When all joints are locked, only goals equal to the start are valid, and collision checking still occurs.

This dynamic locking is the package's native batch-search adaptation, not an upstream RRTC parameter. See the source entry point [rrtc_batch.hh](../src/roboeden_robot/motion_planning/native/rrtc_batch.hh).

### 6.4 Interpolation Configuration

```toml
schema_version = 1

[motion_planning.interpolation]
resolution = 32
```

`resolution` must be a positive integer, not a bool or float. Configuration is read on every call, with no model reload or binding rebuild required. This controls output point density without changing compiled collision-checking resolution; it is not a strict maximum step size or time interval. Simplification uses native defaults. See [shared configuration management](development.md#package-config) for configuration loading from source and wheels.

**Scope:** Final acceptance is discrete geometric validation in the same static environment. This interface does not generate timed trajectories or prove continuous-space safety, dynamics, or grasp stability.

<a id="results"></a>
## 7. Result Structures

### 7.1 `PlanResult`

| Field / property | Type / shape | Meaning |
|---|---|---|
| `joint_names` | tuple[str,...] | Complete joint order |
| `trajectories` | tuple[float32 `(K_i,D)` arrays,...] | Only successful geometric trajectories that passed final validation; lengths may differ |
| `goal_indices` | int64 `(L,)` | Original goal indices corresponding to successful trajectories, in native discovery order |
| `statuses` | tuple[str,...], length B | Status for every original goal |
| `iterations` | int64 `(B,)` | Number of EXTEND operations for each goal |
| `locked_joints` / `fixed_joints` | tuple[str,...] / dict[str,float] | Joints locked for this call, in model order, and their fixed values |
| `search_nanoseconds` | int | Actual total native search time |
| `total_nanoseconds` | int | Entire Python call duration, including postprocessing |
| `simd_batches` | int | Number of native per-lane collision-kernel calls |
| `simd_lane_checks` | int | Number of configuration checks in active lanes, excluding padding |
| `max_active_lanes` | int | Maximum active configuration lanes in one native check; at most 8 for AVX2 |
| `max_active_tasks` | int | Maximum independent goals processed simultaneously in one native check, without counting multiple samples for the same goal repeatedly |
| `success` | bool `(B,)` | Whether each original goal's status is success |

Statuses are `success`, `invalid_start`, `invalid_goal`, `timed_out`, `iteration_limit`, `sample_limit`, or `postprocessing_failed`. With no successful paths, `trajectories` is an empty tuple and `goal_indices` has shape `(0,)`. Outputs are geometric joint trajectories only, without time parameterization. Frozen fields do not imply that internal arrays are read-only.

<a id="ik-result"></a>
### 7.2 `IKResult`

Native solver diagnostics stored in `result.ik`, not a standalone solver entry point without collision checking. Fields cannot be reassigned; arrays are independent and writable, retaining no gradients.

| Field | Type / shape | Meaning |
|---|---|---|
| `joint_names` | tuple[str,...], length A | Solution joint order, matching `ik_joint_names` |
| `solutions` | float32 `(B,R,A)` | All native attempts retained, without dropping failures or sorting |
| `converged` | bool `(B,R)` | Native flag for convergence in both position and rotation; must be checked before using a solution |
| `err_pos` / `err_rot` | float32 `(B,R)` | Native-reported position error (metres) and rotation error (radians) |
| `iterations` | int | Native batch solver iteration count, not independent per-target statistics |
| `device` | str | Currently fixed to `cuda:0`, referring to the solving device, not NumPy storage location |

<a id="collision-ik-result"></a>
### 7.3 `CollisionIKResult`

`CollisionIKResult` is a frozen dataclass: fields cannot be reassigned, but its NumPy arrays and dictionaries are mutable; autodifferentiation gradients are not retained. Outputs are CPU data; GPU IK results have been copied to the CPU before return.

| Field / property | Type / shape | Meaning |
|---|---|---|
| `ik` | IKResult | Complete native IK result, including `(B,R,A)` solutions, convergence flags, errors, iteration count, and compute device |
| `joint_names` | tuple[str,...] | Complete D-dimensional joint order |
| `solutions` | float32 `(B,R,D)` | All completed attempts, including unconverged, out-of-limit, and colliding entries; must not be executed unconditionally |
| `gripper` | dict[str,float] | Actual gripper state used for this call, including resolved maximum-open values when the argument is omitted |
| `within_limits` | bool `(B,R)` | Complete states are finite and satisfy published limits and this call's IK limits; not a convergence or collision conclusion |
| `collision_checked` | bool `(B,R)` | Whether the entry was actually submitted to the collision checker |
| `collision_free` | bool `(B,R)` | Whether a checked entry passed; unchecked entries are False and must be distinguished using checked |
| `num_solutions` | int / None | Requested output limit for the entire batch |
| `selected` | bool `(B,R)` / None | Random-selection mask across the batch; None means no limit on valid solution count |
| `valid` | bool `(B,R)` | Converged, within limits, checked, passed, and finally selected |
| `valid_solutions` | float32 `(L,D)` | Copies of finally selected complete configurations, in target-index/seed-index order; order does not indicate target priority |
| `valid_indices` | int `(L,2)` | `[target_index,retry_index]` corresponding to each valid configuration row; zero-based |

Without valid solutions, all attempts and diagnostics remain, `valid_solutions` is `(0,D)`, and `valid_indices` is `(0,2)`. Empty targets return `(0,R,D)` and `(0,R)` masks while still validating device, model, reference state, gripper, and native IK parameters. Collision conditions are not relaxed to fill a count shortfall.

Out-of-limit or nonfinite native solutions retain their raw values for diagnosis instead of being clamped and changing end-effector positions. These entries are neither collision-checked nor included in `valid_solutions`.

<a id="ik-track-result"></a>
### 7.4 `IKTrackResult`

`IKTrackResult` is a frozen dataclass whose fields cannot be reassigned but whose internal NumPy arrays are writable. Results retain no autodifferentiation gradients and have no implicit boolean conversion indicating solver success.

| Field / property | Type / shape | Meaning |
|---|---|---|
| `joint_names` | tuple[str,...] | Complete joint order |
| `trajectories` | float32 `(B,R,K+1,D)` | Raw candidates and prefixes; index 0 is the start, unfinished positions are NaN; must not be executed directly |
| `completed_steps` | int64 `(B,R)` | Targets accepted by each branch, 0–K; on failure, equals the zero-based index of the first unfinished target |
| `failure_reasons` | str `(B,R)` | First failure reason; empty string for completely successful branches, even if not selected because of the total-count limit |
| `err_pos` / `err_rot` | float32 `(B,R,K)` | Native position/rotation errors at each target, in metres/radians; unattempted positions are NaN |
| `selected` | bool `(B,R)` | Selection mask after sampling across the batch; only completely successful branches may be True |
| `num_solutions` | int / None | Requested total-count limit across the batch |
| `device` | str | `"cuda:0"` |
| `valid` | bool `(B,R)` | Complete tracking success and final selection |
| `valid_indices` | int `(L,2)` | `[group_index,retry_index]` for each output, zero-based |
| `valid_trajectories` | float32 `(L,K+1,D)` | Copies of usable complete trajectories; L is the actual count returned across the batch |

With `group_contexts`, supply one prepared context from this robot per target group instead of shared geometry or `context`. Repeated references can share collision work. The GPU still solves all active groups together at each waypoint; start, state and full segment checks use each group's own scene and attachment after compaction.

Failure reasons include `start_collision`, `ik_not_converged`, `joint_limits`, `state_collision`, `joint_step`, and `motion_collision`. Task-level failures return diagnostics without interrupting other branches. With no successful trajectories, `valid_trajectories` is `(0,K+1,D)` and `valid_indices` is `(0,2)`.

Results are frozen dataclasses, but internal arrays and nested dictionaries are writable. Read validity masks explicitly; result objects have no implicit boolean conversion indicating solver success.

<a id="errors"></a>
## 8. Exception Conventions

| Condition | Outcome | Caller action |
|---|---|---|
| Input errors such as array shape, nonfinite values, or joint-limit violations | `ValueError` | Correct parameters and retry |
| Incorrect native object provenance or failed explicit type checks | `TypeError` | Create settings from the same `robot.backend` |
| Missing robot or model key | `KeyError` | Query available models through `discover` |
| Missing configuration, header, or extension files | `FileNotFoundError` | Restore the corresponding release or build |
| No matching build cache | `RuntimeError` | Explicitly build or restore released bindings |
| ABI, model identity, or hash mismatch | `ValueError` | Release/restore bindings matching the current configuration |
| Trajectory or state collision | `validate` returns False or IK marks an entry invalid | Change the state, path, or environment |
| Colliding planning endpoint | `invalid_start` / `invalid_goal` status | Correct the start or goal |
| Native postprocessing and raw-path fallback both fail final validation | `postprocessing_failed` | That path is not returned; other goals continue normally |
| Native planning endpoints or locked coordinates do not match inputs | `RuntimeError` | Inspect the native kernel; nonconforming paths are not output |
| GPU unavailable | `RuntimeError` | GPU FK/IK does not fall back to CPU; VAMP collision checking and planning remain independently usable |
| SIMD batch bindings not built | `NotImplementedError` | Recompile and load the corresponding release, without per-state fallback |
| No valid IK solutions | All `valid` entries are False | Retain diagnostics; do not infer target unreachability |
| Planning search finds no path | Corresponding goal's `success` is False | Adjust search budget or task; do not infer that no path exists |

JSON/XML parsing, missing required configuration keys, NumPy conversion, native module imports, and system I/O errors may propagate as their original exceptions; the current version does not wrap all errors in custom exception types. Exception text is diagnostic and should not be treated as a stable machine-parsing interface.

<a id="examples"></a>
## 9. Complete Examples

Run the following examples from the repository root in a RoboEden environment with CUDA and released Panda native bindings. They do not execute robot actions. See the [README](../README.md) for installation and Robot camera/voxel use.

<a id="example-planning"></a>
### 9.1 Point-Cloud Filtering, FK, Collision-Aware IK, and Loaded Planning

Filter an observed point cloud once, then reuse the same PCD and attachment for state checking and planning. Explicitly use the start's gripper state to keep locked joints consistent with all IK goals.

```python
import numpy as np
from roboeden_robot import RobotRegistry

robot = RobotRegistry("resources/robots").robot().motion_planning

# Example joint state; applications should supply complete measured joint values.
start = robot.configuration(robot.limits.mean(axis=1))
goal = start.copy()
goal[robot.joint_names.index("robot0_joint1")] += 0.1

# Held-object spheres use the object frame; T_eef_object maps it into the EEF frame.
T_eef_object = np.eye(4, dtype=np.float32)
T_eef_object[2, 3] = 0.4
attachment = {"spheres": [[0.0, 0.0, 0.0, 0.015]], "T_eef_object": T_eef_object}
payload_center = (robot.eefk([start])[0] @ T_eef_object)[:3, 3]
raw_points = np.vstack([robot.fk([start])[0, :, :3], payload_center, [5, 5, 5]])
filtered_points = robot.filter_self_from_pointcloud(raw_points, start, attachment=attachment)

settings = robot.backend.RRTCSettings()
settings.range = 0.25
settings.max_iterations = 1000
settings.max_samples = 1002

# Both EEF targets are acceptable; select at most 100 collision-free IK solutions across the batch.
gripper_names = robot.joint_names[-2:]  # The current Panda's two fingers.
joints = dict(zip(robot.joint_names, start))
gripper = {name: float(joints[name]) for name in gripper_names}
ik = robot.ik(
    robot.eefk([start, goal]), num_solutions=100, gripper=gripper,
    pointcloud=filtered_points, attachment=attachment, query_radius_range=(0.001, 0.2),
)
valid = robot.validate(
    ik.valid_solutions, pointcloud=filtered_points,
    attachment=attachment, query_radius_range=(0.001, 0.2),
)
assert valid.all()
result = robot.plan_trajectory(
    start, ik.valid_solutions, time_limit=0.2, filtered_pointcloud=filtered_points,
    attachment=attachment, query_radius_range=(0.001, 0.2),
    lock_joints=gripper_names, settings=settings,
)
for index, trajectory in zip(result.goal_indices, result.trajectories):
    print("Original EEF target index and finally validated waypoint count:", ik.valid_indices[index, 0], len(trajectory))
    print("Batch EEF transforms:", robot.eefk(trajectory).shape)
print("Per-goal statuses:", result.statuses)
```

Successful results are geometric joint waypoints only; original end-effector target indices are mapped through `ik.valid_indices`. Empty valid-solution sets and no successful paths are both legal results. See [configuration management](development.md#package-config) for shared point radii and interpolation density.

<a id="example-track"></a>
### 9.2 Multiple Trajectory IK Groups with an Attachment

Run from the repository root in a RoboEden environment with CUDA; Panda native bindings must support SIMD state checking. Both target-sequence groups in this example are acceptable, with at most 100 trajectories returned in total.

```python
import numpy as np
import torch
from roboeden_robot import RobotRegistry

torch.manual_seed(7)
robot = RobotRegistry("resources/robots").robot().motion_planning
start = robot.configuration(robot.limits.mean(axis=1))
states = np.tile(start, (2, 3, 1))
states[0, :, 0] = [0.0, 0.03, 0.06]
states[1, :, 0] = [0.0, -0.03, -0.06]
targets = robot.eefk(states.reshape(-1, len(start))).reshape(2, 3, 4, 4)

transform = np.eye(4, dtype=np.float32)
transform[2, 3] = 0.4
attachment = {"spheres": [[0.0, 0.0, 0.0, 0.015]], "T_eef_object": transform}
center = (robot.eefk([start])[0] @ transform)[:3, 3]
raw_points = np.vstack([robot.fk([start])[0, :, :3], center, [5, 5, 5]])
points = robot.filter_self_from_pointcloud(raw_points, start, attachment=attachment)

result = robot.ik_track(
    targets, start, num_solutions=100, filtered_pointcloud=points,
    attachment=attachment, query_radius_range=(0.001, 0.2),
)
print("Valid trajectories across the batch:", len(result.valid_trajectories))
for (group, retry), trajectory in zip(result.valid_indices, result.valid_trajectories):
    assert trajectory.shape == (4, len(start))
    assert np.isfinite(trajectory).all()
print("Source index shape:", result.valid_indices.shape)
```

## Explicit Contexts

See the [context interface](contexts.md) for prepare_context, update_pointcloud, PointcloudUpdateResult, prepare_voxel_context, update_voxel_context, fork_context, VoxelUpdateResult, capture_context, masks_to_attachment, merge_attachments, CommandState, and return_indices. See the [Robot API](robot-api.md#robotprepare_vamp_environment) for Robot's current base-environment cache and held-object derivation.

### `MotionPlanning.ik_kinematics`

```text
mp.ik_kinematics(target_poses, *, retry_configs=None, num_retries=32,
                 joint_limits=None, solver_options=None) -> IKResult
```

Pure CUDA batch IK for explicitly caller-controlled contact strokes. This method
performs **no collision checks**, including self-collision, and builds no collision
environment. Use `ik` for ordinary collision-aware planning.

Targets are finite root-to-EEF rigid transforms `(B,4,4)`. Seeds are arm joints in
`ik_joint_names` order, `(R,A)` shared or `(B,R,A)` per target; supplied seeds determine
the retry count. `num_retries` is a positive integer. Optional `joint_limits` are
finite `(A,2)` bounds contained in published limits; `solver_options` uses the same
native CUDA solver options as `ik`. Invalid inputs raise ValueError/TypeError;
CUDA/resource errors propagate.

Returns `IKResult`: arm-only `solutions (B,R,A)`, `converged (B,R)`, position errors
in metres, rotation errors in radians, iterations and device. Empty target batches
return corresponding empty arrays. Unconverged attempts remain in the result;
callers must inspect convergence, limits and branch continuity. Convergence does
not establish collision freedom or trajectory validity. The operation reuses the
model's cached CUDA solver and does not modify robot state.
