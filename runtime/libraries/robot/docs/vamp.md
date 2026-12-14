# RoboEden VAMP native layer

This document maintains the boundary between repository VAMP sources, native robot Python extensions, and the motion-planning package. Applies to `roboeden-robot 0.1.4`; VAMP source distribution metadata is `vamp-planner 0.6.4`. That version alone does not identify local extension sources; actual build identity uses content hashes in `build.json`.

## 1. Packages and loading

| Object | Location / name | Purpose |
|---|---|---|
| VAMP source distribution | [runtime/third_party/vamp](../../../third_party/vamp/README.md), distribution `vamp-planner`, import `vamp` | Native collision, planning, path processing, environments, and nanobind sources |
| RoboEden native extension | `_roboeden_vamp_<first 16 build-fingerprint characters>` | Compile published configured models, per-lane collision kernels, and batch RRTC into a Python library |
| Published robot artifacts | `runtime/resources/robots/<robot_id>/native/<platform>/` (built-in FR3); development cache `vamp_python/<fingerprint>/` | Extension libraries and `build.json`; loading location comes from `robot_config.json.python_bindings` |
| Application Python package | `roboeden_robot.motion_planning` | Robot discovery, ordinary-data validation, internal scenes, CUDA kinematics, complete planning |

[build.py](../src/roboeden_robot/motion_planning/build.py) reuses VAMP bindings to build RoboEden extensions with independent module names/nanobind domains. `RobotRegistry` loads configured artifacts; explicit `native_dir` can be used for verification. Runtime interfaces never compile. Installing `vamp-planner` alone neither generates RoboEden extensions for `robot_configs` models nor replaces published binding records.

Applications use the [motion-planning API](api.md). Here `robot` means `Robot.motion_planning`; `robot.backend` is the extension module, `robot.native` its selected-robot submodule. Both serve internal adaptation/low-level regressions; native environments/attachments are not public application APIs. Apart from documented `RRTCSettings` usage, native symbols do not promise application-level validation/stability.

## 2. Capabilities and implementation boundaries

| Capability | Native execution | Application entry / contract |
|---|---|---|
| Sphere-model FK, EEF FK | Compiled robot C++ kernels for collision/native adaptation | Public `fk` / `eefk` use PyTorch Kinematics CUDA, not these scalar native bindings |
| Robot-body point filtering | Sphere-center CAPT/SIMD conservative broadphase, exact original sphere distances for candidates; model joints position spheres | `filter_self_from_pointcloud`; package adds global margin and root-posed payload spheres to filter geometry; [implementation](development.md#5-point-cloud-self-filter-compensation) |
| Single-state collision | Model FK, self-collision pairs, environment/payload checks | Single-state `validate` |
| Batch-state collision | CPU SIMD per-lane FK/collision masks, one configuration per lane | `(B,D)` `validate`; [SIMD execution](#simd-collision) |
| Single-task search | Native VAMP RRTC/other planner bindings | Low-level only, not an independent application planning entry |
| Time-bounded batch search | Independent dual-tree scheduling, cross-task SIMD collision, one shared deadline | Native `rrtc_batch`; [batch RRTC](#native-rrtc) |
| Arbitrary joint locks | Batch RRTC samples/extensions fix selected full-model coordinates | Public `lock_joints` maps to native `locked_indices`, fixed values from start |
| Path checks/simplification/interpolation | `CollisionContext` batch checks/native simplification, `Path.interpolate_to_resolution` | Composed inside `plan_trajectory`, rechecking actual output |
| Cross-trajectory segment checks | `CollisionContext.validate_motions` cross-segment SIMD scheduling; reusable vectorized environment | Final `plan_trajectory` validation and per-step `ik_track` connections |

Per-lane collision support combines repository [VAMP patches](../src/roboeden_robot/motion_planning/native/patches/README.md) and robot-header build transformations. [rrtc_batch.hh](../src/roboeden_robot/motion_planning/native/rrtc_batch.hh) implements batch RRTC/dynamic locks. These are RoboEden extensions, not evidence that ordinary `vamp` has identical interfaces. Python composes CUDA FK, batch IK, trajectory IK, batch-wide solution selection, and planning postprocessing; these are not VAMP IK capabilities.

## 3. Data and geometry conventions

- `D` is selected-model joint count in `joint_names()` order. Configurations are CPU float32, revolute joints in radians and prismatic joints in metres. `B` is batch size.
- Clouds are root-frame `(N,3)` points; spheres have centers/radii in metres. Before planning, filter robot/attachment observations at acquisition-time robot state.
- Native `Attachment` stores EEF-relative object transform and object-frame spheres. Collision queries position payloads from each lane's EEF pose; published kernels define exclusions/model pairs.
- Native scenes support CAPT clouds, spheres, capsules, cuboids, and heightfields, including Z-aligned capsule/cuboid types. Batch collision/RRTC reject convex polytopes and internal `cylinders`; `add_capsule(Cylinder(...))` is a capsule. Scalar native GJK supports polytopes, but application APIs do not accept native polytope objects.
- Attachments support sphere sets only; environment support for a geometry does not imply attachment support.
- With `robot_config.json.attachment_collision.ignore_gripper=true`, RoboEden native extensions exclude attachment collisions with the complete `gripper_root_link` subtree. Scalar/SIMD checks, IK filtering, and planning share this rule; gripper/environment, attachment/environment, and existing pairs outside the subtree remain enabled. This is binding-build configuration requiring recompilation after changes; native `Attachment` has no runtime link-exclusion parameter.
- Paths contain geometric joint waypoints, not velocity/acceleration/timestamps. Compiled model `resolution` controls native motion-collision sampling; [runtime/libraries/config.toml](../../config.toml) controls output interpolation density, a different concept.

Collision results cover only published sphere geometry, pairings, and sample locations, not a continuous geometric collision-free proof. Failure to find a path in finite time does not prove infeasibility.

## 4. Maintained native interfaces

These are actual internal adapter dependencies. [API Reference](api.md) governs complete application parameters, exceptions, and results.

| Native entry | Input / return | Constraints |
|---|---|---|
| `native.dimension()` / `joint_names()` / `resolution()` | Model dimension, joint order, compiled collision resolution | Selected model in this extension |
| `native.fk(q)` / `eefk(q)` | Single-state spheres / EEF transform | Not a replacement for public CUDA batch FK |
| `native.validate(q, environment, check_bounds=False)` | Scalar bool; CPU NumPy float32 `(B,D)` → bool `(B,)` | True passes; empty batch returns empty; no motion checks between adjacent configurations |
| `native.batch_validate_width` | Configuration lanes per SIMD block | Current AVX2 width 8; tail padding produces no extra results |
| `native.filter_self_from_pointcloud(pc, point_radius, q, environment)` | Retained points | Native filtering does not read attachment directly; package adds posed payload spheres to a filter-only environment |
| `native.rrtc_batch(start, goals, environment, settings, time_limit, rng, locked_indices=[])` | `BatchPlanningResult` | One batch-wide search budget; only successes enter `paths`, indexed by `goal_indices`; see [results](#native-rrtc-results) |
| `native.Path()`, `append(q)`, `numpy()` | Create/fill paths, export `(K,D)` | Same model/binding; explicitly copy for independent data |
| `path.validate(environment)` | Segment checks, bool | Callers must still check every waypoint state/limits |
| `native.CollisionContext(environment)` | Owned SIMD environment copy | Copies CAPT once on construction; ignores later input changes; one instance cannot query concurrently |
| `native.CollisionContext.update_pointcloud(remove_ids, add_points)` | Native PointcloudUpdateResult statistics | Requires one CAPT from `Environment.add_pointcloud(..., updatable=True)`; batches own points with fixed splits; queries/updates must be exclusive; [public contract](contexts.md#batch-point-cloud-updates) |
| `native.CollisionContext.fork(overlay)` | Independent CollisionContext | Overlay only replaces/clears attachment; deep-copies CAPT/geometry without building, validates payload radii against source range; public mp.fork_context |
| `context.validate(states)` | float32 `(B,D)` → B bool values | Reuses context/native state-collision rules; no bounds checks |
| `context.validate_motions(starts, goals)` | Two float32 `(B,D)` → `MotionValidationResult` | One segment per row, potentially different trajectories; finite/equal lengths; no extra start/limit checks |
| `context.simplify(path, settings, rng)` / `context.rrtc_batch(start, goals, settings, time_limit, rng, locked_indices)` | Native simplification / batch RRTC result | Same contracts as corresponding functions; reuses vectorized environment; search time excludes context creation |
| `native.simplify(path, environment, settings, rng)` | Native result with `.path` | Revalidate waypoints/segments on actual final densified output |
| `path.interpolate_to_resolution(resolution)` | In-place path densification | Positive integer density, no time parameterization |
| `native.halton()` | Selected-model random sampler | Same-binding use; queries advance its state |

`backend.Environment`, `backend.Attachment`, `backend.Sphere`, and settings must come from the same native extension, never cross modules. Direct internal calls may raise `TypeError` for type mismatches, `ValueError` for invalid batch arrays/locks/unsupported geometry; computation failures propagate. Application layers first validate shapes, finiteness, limits, and model identity. Search failures are per-goal statuses, not interface exceptions; see [results](#native-rrtc-results).

Native batch search releases the GIL. Application `MotionPlanning` holds a process-local model lock for complete planning; mutable native environments must not change during queries. Explicit `PlanningContext` reuses scenes across batches; Robot's on-demand manager keeps current body-filtered geometry and independent payload-derived contexts. Callers still own observation freshness; see [contexts](contexts.md).

`MotionValidationResult.valid` contains segment booleans in input order. `simd_batches`, `simd_lane_checks`, `max_active_segments` count kernel calls, valid sample lanes, and maximum distinct segments per call. Empty batches return empty results/zero counters. Scheduling supports unequal/zero-length segments. Each matches VAMP `validate_vector` float32 initial fractions/repeated-subtraction order, includes the goal, and does not replace independent start checks. Lanes can sample different trajectories; a failing lane does not reject others. Contexts reject polytopes/cylinders and preserve current-model sphere-attachment pairing rules.

<a id="simd-collision"></a>
## 5. SIMD state checks

Native batch `validate` accepts contiguous/noncontiguous CPU NumPy `(B,D)`, converting to float32. Wrong column counts/nonfinite values raise `ValueError`; native bounds checks run only for `check_bounds=True`. Public [validate](api.md#validation) always checks published limits. Native results are per-state bools: empty `(0,)`, scalar bool for one state; adjacent-state motions are not checked.

CPU SIMD operates separately from CUDA FK/IK. Each lane stores different joints; native code transposes W states into joint-wise vectors, computing vectorized FK/self/environment masks independently. Tail batches pad with the last row without returning padding results. One collision does not reject other lanes.

**Rejected geometry and reasons:** Upstream exact GJK checks lanes and stops at first collision, so batch environments containing ConvexPolytope raise ValueError even if distant. Low-level scalar checks support polytopes; public APIs accept neither native polytopes nor environments. Internal `Environment.cylinders` is also rejected because upstream robot checks do not implement it. Python `add_capsule(Cylinder(...))` adds to the supported capsule collection.

CAPT traversal gathers each lane's own tree nodes; final search gathers one candidate per active lane each round and masks completed lanes. Kernels neither call scalar CAPT queries/per-state robot checks nor split failed batches for retries. Primitives preserve upstream sign-bit boundary semantics; CAPT keeps inclusive equidistant-boundary comparisons.

One native batch call converts scalar to SIMD environment once for all blocks. This copies existing CAPT buffers once but does not rebuild trees. Native environment construction is separate. Public `validate` builds scenes for direct geometry but reuses SIMD environments for `context`. Robot caches belong to instances, not shared across processes.

Environments/attachments are posed in call-local copies without modifying inputs. Missing `batch_validate_width` requires rebuilt bindings; package raises `NotImplementedError`, with no scalar fallback/runtime compilation. See the [development guide](development.md#simd-build) for builds, diagnostic kernels, and performance reproduction.

<a id="native-rrtc"></a>
## 6. SIMD batch RRTC

Eight CPU AVX2 lanes sample motions for different goals. Scalar schedulers manage dual trees/random sampling, nearest-neighbor search is scalar linear scanning, and endpoint/direct/EXTEND/CONNECT checks use `fkcc_mask` or `fkcc_attach_mask`. Lanes, tails, and unequal CONNECT lengths do not reject one another. Fewer than eight tasks may use multiple samples of one motion across lanes. Environment vectorization occurs once for all tasks.

```text
result = native_robot.rrtc_batch(
    start, goals, environment, settings, time_limit, rng, locked_indices=[],
)
```

| Parameter | Contract |
|---|---|
| `start` | CPU float32 `(D,)` joints, all finite |
| `goals` | Numeric `(B,D)` sequence, all finite; empty allowed |
| `environment` | Same-binding native environment supporting clouds, spheres, capsules, boxes, heightfields, sphere attachments; no polytopes/internal `cylinders` |
| `settings` | Native `RRTCSettings`, positive finite `range`, `max_samples >= 2` |
| `time_limit` | Positive finite seconds; shared wall-clock search budget |
| `rng` | Same native-model RNG; calls advance state |
| `locked_indices` | Default empty; unique nonnegative joint indices below `D`, fixed at `start` |

Invalid inputs/backend failures raise exceptions; unsuccessful searches use statuses. Out-of-bounds/colliding starts/goals are `invalid_start` / `invalid_goal`. Filter robot/attachment observation points before supplying clouds.

<a id="native-rrtc-results"></a>
### 6.1 `BatchPlanningResult`

Read-only `BatchPlanningResult` fields:

| Field | Type / meaning |
|---|---|
| `paths` | Native `Path` list for successes; empty if none |
| `goal_indices` | Original goal indices paired with `paths`; successes in discovery order |
| `statuses` | Length `B`, input-goal order |
| `iterations` | Length `B`, per-goal EXTEND counts; direct successes zero |
| `nanoseconds` | Actual total environment vectorization, endpoint checks, direct connections, search, in ns |
| `simd_batches` | Actual native mask-kernel calls |
| `simd_lane_checks` | Configuration checks in valid task lanes, excluding padding |
| `max_active_lanes` | Maximum valid configuration lanes per call, at most eight; one task may use several |
| `max_active_tasks` | Maximum distinct goal tasks per call, at most eight |

`statuses` values: `success`, `invalid_start`, `invalid_goal`, `timed_out`, `iteration_limit`, `sample_limit`. Goals whose endpoint checks miss the deadline are `timed_out`, without inferred feasibility. Returned paths pass sampled collision checks at compiled model `resolution`, not an analytic continuous-space collision-free proof.

<a id="rrtc-scheduling"></a>
### 6.2 Scheduling and time budget

Goals are shuffled then round-robin scheduled; input order is not priority. Each has independent dual trees. A scheduling step performs one EXTEND or one CONNECT increment; unconnected goals continue in later rounds. `RRTCSettings` limits each goal's iterations/samples.

The budget is cooperative wall-clock. Timing begins before native input conversion/environment vectorization; deadlines are checked at endpoint checks, every SIMD sample, before scheduling groups, and every 256 nearest-neighbor nodes. Individual kernels, up to 256-node scans, environment conversion, result assembly, and Python-object conversion are nonpreemptible, so return time may exceed budget. Python input conversion precedes binding entry; complete-path simplification/densification/final validation is separately timed outside search.

Arbitrary locks operate directly in the full model: selected random coordinates are overwritten with start values; every goal must match those values exactly, and EXTEND/CONNECT/output preserve them. Invalid/duplicate/out-of-range indices or mismatched locked goal coordinates raise `ValueError`. Public `lock_joints` takes joint names. Internal projected models still support same-thread `_set_fixed`. Attachments follow each lane's EEF and participate in environment/model checks using allowed model pairings.

## 7. Builds, verification, and licensing

Native targets are Linux x86_64, AVX2/FMA/BMI2; libraries must match Python SOABI, model, and dependencies. VAMP collision/planning requires no CUDA; public FK/IK uses it.
Binding builds verify/apply exact-baseline patches and compile models/`rrtc_batch.hh`; source hashes form build identity. Runtime only loads artifacts, never automatically compiles. See [native binding lifecycle](development.md#3-native-binding-lifecycle) for publication/recovery/cache rules and [tests/acceptance](development.md#testing) for regressions/performance.

VAMP retains [Apache-2.0](../../../third_party/vamp/LICENSE.txt); patches retain licensing and verified baseline/result hashes without claiming an unknown upstream commit.
