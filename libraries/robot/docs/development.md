# Architecture and build guide

Applicable version: `roboeden-robot 0.1.4`. See [API Reference](api.md) for public contracts, [README](../README.md) for entry points, and [VAMP native layer](vamp.md) for native implementation. This guide is for maintainers of robot adapters, native builds, and library code.

## 1. Components and dependencies

```text
Caller
  └─ RobotRegistry / MotionPlanning
       ├─ config.py: model discovery and publication-data validation
       ├─ api.py: input validation, public API, trajectory reports
       ├─ kinematics.py: PyTorch Kinematics CUDA batch FK/IK
       ├─ ik_collision.py: complete joint states, gripper configuration, batch collision composition
       └─ Published native Python extension
            ├─ Upstream VAMP nanobind bindings
            ├─ Model headers from robot_configs
            ├─ BatchRRTC: cross-task SIMD search and dynamic joint locking
            └─ CollisionContext: environment snapshots and cross-trajectory/cross-segment SIMD checks
```

| Component | Responsibility | Source |
|---|---|---|
| Model configuration | Parse published manifests, joints/limits, filtering margins; validate file hashes | [config.py](../src/roboeden_robot/config.py) |
| Robot observations | Configured camera FK; synchronized RGB-D/joint/EEF/base snapshots; mask-to-attachment conversion | [model.py](../src/roboeden_robot/model.py) |
| Object sphere models | CUDA projection/principal axes/grid merging, compressed-point hulls, protrusion/filter-gap constraints | [attachments.py](../src/roboeden_robot/attachments.py) |
| Attachment visualization | Overlay saved generation-time world pose on original color Voxels | [visualization.py](../src/roboeden_robot/visualization.py) |
| Python API | Native adaptation, FK batches, trajectory diagnostics, RRTC validation | [api.py](../src/roboeden_robot/motion_planning/api.py) |
| CUDA kinematics | GPU chains from sphere URDF, batch FK, native batch IK | [kinematics.py](../src/roboeden_robot/motion_planning/kinematics.py) |
| IK/collision composition | Reuse native IK, complete robot configurations, call the unified batch-check boundary | [ik_collision.py](../src/roboeden_robot/motion_planning/ik_collision.py) |
| Trajectory IK | Multi-sequence CUDA warm starts, batch-state filtering, native segment checks, batch-wide selection | [ik_track.py](../src/roboeden_robot/motion_planning/ik_track.py) |
| Native builds | Generate binding instantiations, compile, verify imports, manage caches | [build.py](../src/roboeden_robot/motion_planning/build.py) |
| SIMD build adaptation | Verify VAMP patches; generate per-lane collision kernels from published headers | [native_support.py](../src/roboeden_robot/motion_planning/native_support.py) |
| Build definition | Reuse upstream environment, settings, and robot bindings | [CMakeLists.txt](../src/roboeden_robot/motion_planning/native/CMakeLists.txt) |
| Arbitrary joint locking | Dynamically fix chosen coordinates during batch search; full-model FK/collision | [rrtc_batch.hh](../src/roboeden_robot/motion_planning/native/rrtc_batch.hh) |
| Environments/batch segments | Per-call owned SIMD snapshot, cross-trajectory scheduling, native sampling arithmetic | [collision_context.hh](../src/roboeden_robot/motion_planning/native/collision_context.hh) |
| Published partition bindings | Internal fixed-partition projection types for low-level adaptation/regression | [locked_model.hh](../src/roboeden_robot/motion_planning/native/locked_model.hh) |
| Robot publication integration | Compile/validate a robot's bindings before publishing artifacts | [python_bindings.py](../../../support/mcps/robot_spheres/src/robot_spheres_mcp/python_bindings.py) |

The Python layer implements no replacement collision algorithm or searcher. Public entry points are batch FK, collision-filtered `ik`, `ik_track`, body/payload point-cloud filtering, state collision checks, and complete batch planning. Scenes/attachments enter as arrays/dictionaries; native objects are constructed internally. `plan_trajectory` reuses one environment for endpoint checks, RRTC, native simplification, interpolation, and final validation. Raw planning and per-segment reporting remain private implementation details.

Batch FK/IK uses PyTorch Kinematics CUDA tensor operations and native `PseudoInverseIK`. `ik` calls a private CUDA adapter, then sends eligible complete states to one SIMD collision-kernel call. Each `ik_track` step puts all surviving branches in one CUDA IK call, warm-starting each with its own previous configuration. SIMD filters complete candidate states; eligible connections from that step form one native batch query including payload geometry. Non-IK joints stay fixed to each group's start; failed branches stop without affecting others. `num_solutions` is a batch-wide cap. Excess successful candidates are selected randomly on CUDA, not prioritized by input order.

Final trajectory validation batches waypoints from every path, then batches segments across paths. Internal `CollisionContext` owns one scalar-to-SIMD environment conversion; search, simplification, state, and segment checks share its CAPT/attachment. Without context it is created for that call; explicit contexts are retained/updated by callers. Robot's on-demand environments can update this index across observations. Each segment preserves native `validate_vector` initial W samples and iterative subtraction sequence. A round-robin queue assigns different segments to SIMD lanes; failed segments stop sampling. Check density, floating sampling arithmetic, collision pairs, and payload rules remain unchanged. Extensions reuse VAMP `init_robot` with separate module names/nanobind domains, isolated from installed `vamp`.

### 1.1 Dependency environment

| Category | Dependencies |
|---|---|
| Python runtime | Python `>=3.11`, NumPy `>=1.24,<3`, SciPy `>=1.10`, PyTorch `==2.7.1`, PyTorch Kinematics `==0.10.0`, `roboeden-pointcloud>=0.1.2,<0.2` |
| GPU batch FK/IK | CUDA-enabled PyTorch, matching NVIDIA driver, usable `cuda:0`; no CPU fallback |
| Python build | setuptools `>=68` |
| Native build | GCC/G++, GNU patch, Python development headers, CMake `>=3.18`, nanobind `>=3.1,<4` |
| Native sources | VAMP, Eigen, nigh, pdqsort, SIMDxorshift, cddlib |
| Tests | pytest `>=8`, CUDA GPU, published FR3 (legacy Panda tests require a separate publication), robot-spheres independent FK tools, SAPIEN bridge, Vulkan rendering |

Current build targets Linux x86_64 with AVX2/FMA/BMI2. Python `>=3.11` does not mean one library works across Python ABIs; use a matching build after changing interpreters.

Install build/test dependencies in the existing project SAPIEN environment:

```bash
source tools/installation/activate.sh
python -m pip install -e libraries/pointcloud -e "libraries/robot[build,test]"
```

Native builds reuse repository third-party sources without downloading/updating them. Restore the project toolchain before building models if the published environment is missing.

### 1.2 GPU model and resource lifecycle

`kinematics.py` imports PyTorch, checks CUDA, and creates chains only on first batch FK/IK or reading `ik_joint_names`. VAMP-only calls do not initialize CUDA, and top-level package import does not import torch. Device is fixed to `cuda:0`, precision to float32. FK/IK retain NumPy input/output boundaries, use GPU tensors internally, and synchronize as needed when returning to CPU. GPU availability is distinct from `torch.compile`, which is explicitly enabled through native options, not the default.

The adapter revalidates sphere URDF/JSON hashes. In-memory URDF removes visualization-only visual/collision tags while preserving link/joint definitions for the native parser; the file is unchanged. Sphere geometry is read from validated JSON; GPU link transforms position centers without changing radii.

VAMP generation may reorder spheres. First `fk` uses three fixed-seed states to map GPU and VAMP sphere order once (SciPy assignment), requiring maximum coordinate/radius error at most `2e-5`; the mapping is cached on the model. Later full FK batches use GPU, not per-state VAMP. Maintained regressions compare independent states sphere-by-sphere at `3e-6` tolerance. Single-state FK exists only in low-level VAMP for adaptation/independent tests, not as a public package method.

Reusing `MotionPlanning` reuses GPU chains/sphere-order mapping; a registry caches models returned by `registry.robot(...)`. Recreate after published-model changes. GPU chains are process-local and reload in new processes. Concurrent calls share PyTorch RNG, without identical-result guarantees. GPU memory scales with batch size; callers may split batches. IK caches at most four solvers by limits/solver_options, refreshing initial guesses/retries and clearing iteration state each call; results are not cached. Compilation is off by default; JIT follows PyTorch caching/first-compilation behavior when enabled.

CPU SIMD collision checks require bindings containing the package's VAMP patches; see [VAMP SIMD checks](vamp.md#simd-collision). Public IK combines CUDA solving with CPU SIMD collision filtering.

## 2. Robot configuration contract

The configuration root is normally repository `resources/robots`. Each robot occupies a same-named subdirectory; `robot_config.json.robot_id` must match it.

`attachment_collision.ignore_gripper` is boolean, default `false`. When `true`, building resolves the complete URDF subtree at `gripper_root_link` (root, fixed links, moving fingers) and excludes those links from native attachment checks. Ordinary self-collision, robot/environment, attachment/environment, and existing attachment checks outside the subtree remain. This is compile-time configuration, not a per-call parameter. After changes run `python -m robot_spheres_mcp.python_bindings resources/robots/<robot_id>`; loading checks resolved links against build identity. Missing gripper roots, nonboolean values, and unknown keys fail.

The native build adapter applies this rule before generating both scalar/SIMD kernels. Published generic Cricket headers and their geometry hashes stay independent. External programs using generic headers do not automatically inherit it.

| File / setting | Purpose |
|---|---|
| `robot_config.json.models` | Model kinds, each mapped to a publication stem |
| `<kind>_vamp.json` | Model identity, paths, hashes, kernel joint order, compilation information |
| Manifest-referenced source URDF | Joint types, finite limits, root link |
| Manifest-referenced header, sphere URDF/JSON | Published-model integrity validation and native builds |
| `controllable_joint_order` | Published arm/gripper partition; does not restrict dynamic runtime joint locking |
| `gripper_vamp.json` | Gripper joint set, disjoint from active joints and together covering the full robot |
| `open` in the `graspgenx_config` reference | Maximum opening when composed IK omits gripper; configuration-only, without a GraspGenX Python dependency |
| `pointcloud_self_filter` | Global filtering margin, corresponding sphere hashes, offline-generation basis |
| `python_bindings` | Published native-extension relative directory and hash record |

Models with URDF but no `<kind>_vamp.json` are excluded from runtime discovery. Current adaptation requires finite limits, independent scalar joints, and correct kernel order. Absolute publication paths containing `resources/robots/<robot_id>` can relocate to the current robot directory; model files cannot escape it. See [robot configuration requirements](../../../resources/robots/README.md).

Currently validated models are listed below. These describe repository artifacts, not hardcoded robot-name restrictions in generic adapters.

| Model | Joints | Collision spheres | Compiled resolution |
|---|---|---|---|
| `fr3_real/robot` | 9 | 245 | 32 |
| `fr3_real/gripper` | 2 | 117 | 32 |
| `libero_panda/robot` | 9 | 266 | 32 |
| `libero_panda/gripper` | 2 | 114 | 32 |

<a id="package-config"></a>
### 2.1 Shared Python package configuration

Source configuration is [libraries/config.toml](../../config.toml), with top-level `schema_version = 1` and separate package namespaces. Robot geometry lives in `resources/robots`, separate from package runtime settings.

`motion_planning.interpolation.resolution = 32` controls output-waypoint densification in `plan_trajectory` final interpolation, not compiled collision-check resolution. RRTC parameters use native settings; simplification uses native defaults.

`pointcloud.voxel_radius_m = 0.005` is the [pointcloud package](../../pointcloud/README.md) voxel circumsphere radius. Independent `motion_planning.point_radius_m = 0.002` sets VAMP obstacle-point spheres and base self-filter expansion. `ik`, `ik_track`, `validate`, `plan_trajectory`, and `filter_self_from_pointcloud` read it for `point_radius=None`. Explicit nonnegative radius wins, including zero. Configuration is read each call; same-stage filtering/collision/planning use one point_radius, not inferred from voxel resolution.

`robot.attachment.max_spheres = 4096` bounds mask-to-sphere grid/output budgets; `robot.attachment.max_protrusion_m = 0.005` bounds Euclidean protrusion relative to the observed convex hull.
`robot.attachment.max_uncovered_gap_m = 0.005` independently limits maximum inward gap. There is no coverage-fraction parameter; all valid mask-depth points must have uncovered gaps strictly below the smaller of this bound and actual self-filter expansion.
GPU cell means compress the cloud; CPU Qhull receives at most the sphere budget. Their hull lies inside the original observed hull, without extra volume from enclosing cell corners.
Interior sphere radii are limited by minimum hull-face clearance/protrusion bounds; degenerate geometry retains only small observed-center spheres.
Candidates normally provide linear-complexity gap upper bounds from assigned spheres; only inconclusive points inspect all spheres in chunks.
Reduction computes cell-sample bounding-sphere/candidate-volume certificates on CUDA, with distance matrices chunked to about four million elements. CPU NumPy packs bitsets; Python integer operations perform greedy coverage from two starting strategies, redundancy removal, and two-for-one local replacement.
Every witness sphere's full volume must lie inside at least one output sphere expanded by the actual gap bound, covering candidate interiors as well.
Candidate coverage/reverse witness bitsets guide replacements, filtering candidates by witness intersections rather than rescanning all candidates for every replacement pair.
If single-sphere certification fails, retain the validated candidate set. Reduced models still recheck every raw valid depth point. This heuristic promises neither global optimality nor lower runtime for fewer spheres on every input.
Budget limits can cause quality failure; fail instead of relaxing protrusion/gap thresholds.
Observation updates save EEF pose from the same FK; mask conversion does not recreate chains/recompute FK.
On successful generation, `model.py` atomically saves read-only attachment copies/generation-time world transform; getters copy arrays. Clearing attachment leaves observations intact; planning state remains explicit in arguments.
`visualization.py` overlays saved world pose on original `VoxelGrid`, reusing sibling pointcloud/Plotly dependencies without another rendering backend. Voxels stay complete; static acceptance figures may use explicitly labeled spatial cropping, while interactive views include the entire input scene.

Maintained regression entry points are in `tests/`. Previously confirmed asset/Voxel presentation reports have been cleaned; machine-local historical experiment scripts are no longer development entry points.

Revalidate after changing public cloud/mask/joint/geometry inputs. Camera extrinsics come from configuration/FK; saved ground truth cannot correct results under test. Run affected maintained tests after source changes; historical measurements are not current-version acceptance.

Package [package_config.toml](../src/roboeden_robot/package_config.toml) is a relative symlink to the shared file, keeping one source configuration. Wheels include actual contents as installed package resources, independent of repository/current directory; sdists include contents too.

- Source/editable install: modifying shared configuration affects the next call.
- Wheel install: defaults use the build-time snapshot. To centrally configure multiple running packages, explicitly provide shared TOML through `config_path`, without editing site-packages.
- Explicit `config_path` reads the entire file without merging defaults; missing fields, unsupported schema, or nonpositive/noninteger density fail directly.
- Environment overrides and persistent configuration caches are unsupported.

## 3. Native binding lifecycle

### 3.1 Generation and publication

robot-spheres publication proceeds as follows:

1. Verify selected models match C++ build records.
2. Stage models and calculate global self-filter margins.
3. Compile current-robot native Python bindings, including published full robot, gripper, and applicable locked-gripper models.
4. Verify extension imports, sphere FK, EEF FK, and collision interfaces in an independent process.
5. Commit published artifacts and `robot_config.json.python_bindings`.

`publish_robot` returns a long-running `job_id`; callers must poll for success. Compilation/validation failures leave current published artifacts usable. Same-robot publications are serialized; separate robots build independently, without rebuilding others when adding one.

`robot_config.json.python_bindings` is authoritative for loading directory, module name, build-manifest hash, extension hash, and optimization. Built-in FR3 bindings are distributed through Git under `native/linux-x86_64-cp311/` with libraries/`build.json`. Development builds in `vamp_python/<fingerprint>/` are not committed. Registering one updates current configuration; before publishing, return validated artifacts to the distribution directory and update receipts. See [dependencies/distribution](../../../docs/dependencies.md).

`robot_rebuild.sh` / `gripper_rebuild.sh` regenerate/validate headers, then reuse this publication transaction to update bindings at the recorded optimization level. Sphere-model modifications should use refinement/build/publish.

### 3.2 Restore published bindings

Run in the project environment with robot-spheres/build dependencies installed:

```bash
python -m robot_spheres_mcp.python_bindings resources/robots/fr3_real
```

To validate/register an existing matching build:

```bash
python -m robot_spheres_mcp.python_bindings resources/robots/fr3_real \
  --native-dir runs/support/native-build
```

Replace the second command's path with the actual build directory. Recovery updates the robot's binding record; configuration always determines the published loading entry. Runtime APIs do not compile.

### 3.3 Build caches and invalidation

Build fingerprints include model identities/file hashes, active-joint indices, binding-generation code, relevant upstream sources, dependency paths/content hashes, Python SOABI, nanobind version, optimization, and selected C/C++ compiler. Compiler identity records resolved `CC` / `CXX` paths, executable hashes, version output/arguments, and `CFLAGS`, `CXXFLAGS`, `CPPFLAGS`, `LDFLAGS`. Matching fingerprints/binary hashes reuse artifacts; mismatches build incrementally in persistent workspaces, retaining reusable objects.

| Change | Handling |
|---|---|
| Filtering margin or ordinary profile metadata only | No rebuild; recreate registry/model to read settings |
| Headers, model manifests, native binding-generation code, or planning-joint partition | Generate/load a matching new build |
| Python ABI change | Restore bindings in the target interpreter |
| Python API batching/report wrappers only | No native rebuild |
| Published library cache deleted | Explicitly restore; default loading reports missing files |

Changing compiler/environment parameters creates new cache identity; CMake uses the fingerprint's compiler path. Fingerprints do not capture all system state, e.g. wrapper-internal toolchains or dynamic system libraries. Rebuild/validate in a new cache after changing such dependencies.

Batch-search bindings come from [rrtc_batch.hh](../src/roboeden_robot/motion_planning/native/rrtc_batch.hh), using cross-task SIMD mask kernels. Complete `plan_trajectory` reuses native simplification, densification, and final validation after search. Search/full-call times are separate; see [VAMP scheduling](vamp.md#rrtc-scheduling).

## 4. CLI reference

Entry points: `python -m roboeden_robot` or installed `roboeden-robot`.

### 4.1 `list`

```bash
python -m roboeden_robot list --robot-configs resources/robots
```

`--robot-configs` is optional and uses documented default directory resolution. The command validates published models and prints a JSON identity list, without loading/compiling native libraries.

### 4.2 `build`

```bash
python -m roboeden_robot build --robot-configs resources/robots
```

This local-build command builds one extension for all published models found under the root, unlike per-robot isolated publication.

| Parameter | Default | Description |
|---|---|---|
| `--robot-configs` | Default configuration root | Model discovery root |
| `--vamp-source` | `third_party/vamp` under the configuration-root parent | VAMP source root |
| `--vendor-dir` | `third_party/robot_spheres/vendor` under the configuration-root parent | Existing third-party sources |
| `--eigen-include` | Automatic discovery | Include root containing `Eigen/Core` |
| `--cache-dir` | `runs/support/motion_planning/native`, relative to configuration-root parent | Local build cache |
| `--jobs` | Automatic | Positive integer overrides automatic CPU-affinity/available-memory/cgroup-v2 budget, capped at 4 automatic jobs |
| `--optimization` | `"1"` | `"0"`, `"1"`, `"2"`, `"3"` map to GCC `-O` levels |

Eigen discovery searches the current Python environment, system directories, and published include records. Automatic concurrency reserves 8 GiB for the system and budgets 8 GiB per job, combined with CPU count in range 1–4; unavailable memory information defaults to 1. Explicit `--jobs` overrides this. O0 supports quick validation; higher optimization may increase build time/memory.

Success prints the artifact directory alongside compilation logs, not pure JSON. Local builds do not update published records automatically; explicitly use `RobotRegistry(native_dir=...)` or register through recovery. Published robots do not automatically switch to newly cached builds.

## 5. Point-cloud self-filter compensation

Offline generation is robot-spheres [self_filter.py](../../../support/mcps/robot_spheres/src/robot_spheres_mcp/self_filter.py). Publication reads quality reports matching sphere hashes, rounding maximum sampled uncovered gaps for inscribed links upward to 0.5 mm; enclosing links add zero margin. Values above 15 mm are rejected.

`pointcloud_self_filter.global_extra_margin_m` is the maximum margin across full-robot and independent-gripper links. Runtime reads only this global value and checks sphere hashes, without rerunning quality evaluation. The legacy Panda example uses 0.0125 m plus default independent collision-point radius 0.002 m, for actual expansion 0.0145 m.

This removes observed robot/attachment points, without changing collision spheres, environment-obstacle radii, or planning clearance. Global compensation may remove real object points near robot surfaces; interpret filtering according to observation use. Finite sampling is not a continuous coverage proof.

Generate/check filtering configuration:

```bash
python -m robot_spheres_mcp.self_filter resources/robots/fr3_real
python -m robot_spheres_mcp.self_filter resources/robots/fr3_real --check
```

The first refreshes configuration; the second only checks consistency with published quality snapshots.

Filtering uses native VAMP EEF FK and `Attachment.set_ee_pose` to position payload spheres in the acquisition root frame, adds posed spheres to a filtering-only environment, then calls native `filter_self_from_pointcloud`. Input points are not environment obstacles; CUDA is not initialized. Robot/payload use the same global expansion, without mutating attachment.

Native filtering builds a temporary CAPT of robot/payload centers, conservatively enveloped by maximum sphere radius, and SIMD-rejects distant points. Potential hits retain original scalar robot-sphere formulas/environment checks, querying the environment at most once. Floating compensation expands broadphase only, not final filter radii. Fewer than 256 points/16 spheres, nonfinite data, or unsupported accelerated numeric ranges use exact per-point checks; nonsphere environments retain original checks. Boundary rules, order, and duplicates remain; cross-observation indices are not reused. Verified `native/patches` maintain this implementation; changes require rebuilding/registering Python bindings.

## 6. Concurrency and native entry points

`plan_trajectory` shares a process-local lock by native module/model, held through postprocessing/final validation. `lock_joints` indices/fixed values are current native-call data constraining full-model sampling, not fixed-partition thread-local projection values. Scenes are constructed internally, not exposed.

Native batch search releases the GIL; same-model public planning remains serialized by the model lock, without same-model multithread speedup guarantees. CUDA batch FK/IK protects model GPU chains/per-solve limits with locks. Use independent processes/model loads for parallel planning.

`robot.backend` / `robot.native` serve internal adaptation/native regression. Apart from explicitly documented `RRTCSettings`, application calls use public methods with ordinary data. Other upstream planners, native environments, and private locked-gripper `_set_fixed` are outside the public contract.

<a id="testing"></a>
## 7. Tests and acceptance

Run from the repository root. GPU regressions remove inherited `LD_LIBRARY_PATH` to isolate PyTorch loading from external dynamic-library paths:

```bash
# Integration regressions for Python API and published native models.
env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q libraries/robot/tests

# Robot configuration, filtering margins, independent native FK/collision, published Python bindings.
python resources/robots/tools/validate_config.py resources/robots/fr3_real --native

# Publication transaction and filtering-configuration generation regressions.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  support/mcps/robot_spheres/tests/test_self_filter.py \
  support/mcps/robot_spheres/tests/test_publish_replacement.py
```

Tracking regressions are in [test_ik_track.py](../tests/test_ik_track.py), covering triple-digit batch-wide outputs, CUDA per-target warm starts, shared environments, payload-state/segment collision, locked grippers, failure isolation, empty batches, and validation.

Observation-boundary regressions in [test_observed_configuration.py](../tests/test_observed_configuration.py) use prebuilt full-robot/gripper models to check all upper/lower-bound projections, explicit valid references, raw-measurement preservation, strict goals, and continued native planning. Python-only adaptation changes neither native limits nor bindings and needs no rebuild. Observation conversion must verify camera FK, diagnostics, and snapshot preservation after failure.

Tests cover collision-filtered IK (default/explicit gripper, one batch-check call, limits/nonconvergence/collision masks, propagated exceptions); CUDA batch IK (target/seed batching, native sampling, nonconverged-result retention, limit recovery, empties, mandatory GPU); CUDA/native FK; independent URDF EEF references; environment/attachment collision; body/payload point filtering (rotation/translation, multispheres, expansion, observed states, empties, unchanged inputs); RRTC detours; exact arbitrary-subset/all-joint locks; segment collision; trajectory diagnostics; complete-flow input clouds remaining unfiltered; endpoint prechecks; native postprocessing; rejected final validation; shared-config rereads; input boundaries; model relocation; build hashes; publication rollback.

Complete sphere generation has independent validation entry points; API tests cover only runtime/model adaptation.

<a id="simd-build"></a>
## 8. VAMP SIMD patches and generation

Builds automatically call `native_support.ensure_patched`, verify before/after SHA-256 from `native/patches/manifest.json`, and patch only exact baselines. Already-applied versions pass idempotently; unknown versions fail explicitly. Build identities include patch manifests, postprocessing generation code, and VAMP source hashes. `generate_model` creates per-lane Cricket kernels in incremental workspaces, splits five large functions into separate translation units, and explicitly instantiates AVX2 width 8. Bindings, dynamic-lock searches, and internal projection models reuse compiled kernels, avoiding repeated parsing/inlining. Original sphere geometry, exclusions, published headers/manifests remain unchanged; production scalar/mask collision arithmetic stays unrolled. Publication and `python_bindings.refresh` share this build path and verify batch results before installing bindings. Runtime never compiles automatically.

Workspaces are `<cache_dir>/workspaces/<workspace_key>/`. Keys distinguish robot-configuration roots, source/dependency paths, compiler/arguments, Python ABI, and optimization; a separate full fingerprint records source contents. Generated files write only on content change, while CMake retains dependencies/objects. Large kernels reside in a separate `vamp_kernels` object library without fingerprint-varying nanobind domains; planning/validation-binding changes reuse unchanged kernels. Model changes rebuild affected models; common collision headers/dependencies update markers and rebuild affected kernels. Interrupted workspaces are retained for resumable compilation.

Temporary publication configuration copies pass the actual configuration root as build `workspace_root`, so temporary names do not defeat incremental reuse. This controls workspace location only, not model/dependency fingerprints or publication validation.

`<cache_dir>/<build fingerprint>/` is an immutable publication cache validated through separate-process loading, containing the extension/`build.json`. Matching fingerprints validate/reuse artifacts directly. Publication caches differ from writable workspaces; workspaces cannot be supplied as `native_dir`. For a cold build, remove the corresponding workspace only with no build process running; normal cleanup should preserve incremental objects.

Aggregate kernels may exit when any lane collides; per-lane kernels retain independent results. Diagnostic `fkcc_debug` traverses order-preserving pair tables to retain generated-model collision-report order. Unknown generator control flow fails building.

### 8.1 Kernel regression and performance entry points

| Area | Entry point and measurement scope |
|---|---|
| SIMD/scalar comparison | [test_simd_collision.py](../tests/test_simd_collision.py): tail batches, mixed lanes, geometry, attachment, limits, projection models |
| CAPT comparison | [capt_masks.cpp](../tests/native/capt_masks.cpp): per-lane comparison with scalar queries/exhaustive distances |
| CAPT batch additions/deletions | [capt_updates.cpp](../tests/native/capt_updates.cpp): fixed splits, representative deletion, duplicates, empty trees, per-lane/aggregate SIMD versus exhaustive/full rebuild; [test_pointcloud_updates.py](../tests/test_pointcloud_updates.py) checks public APIs, states/segments, independent snapshots |
| Incremental voxel contexts | [test_voxel_context.py](../tests/test_voxel_context.py): RGB-D→voxel→centers, GPU ID retention, independent snapshots, failed batches without mutation |
| Robot environment cache | [test_vamp_environment.py](../tests/test_vamp_environment.py): on-demand creation/updates, observation reuse, camera subsets, stable IDs, payload-copy isolation, metadata rebuilds, failure preservation |
| Patches/generator | [test_native_support.py](../tests/test_native_support.py): idempotence, incompatible-source/unknown-control-flow rejection |
| Native RRTC | [test_batch_planning_native.py](../tests/test_batch_planning_native.py): goal indices, nonmultiples of eight, independent tasks, payloads, detours, deadlines, locks, exceptions |
| Complete planning | [test_batch_planning.py](../tests/test_batch_planning.py): postprocessing, final validation, failure isolation |
| SIMD performance | simd_collision.py (machine-local historical/experimental material, not distributed): same module/environment, per-state/batch queries; excludes builds/imports/tree creation |
| RRTC performance | batch_planning.py (machine-local historical/experimental material, not distributed): per-goal native RRTC reference, active lanes/distinct tasks, scene/build identity; includes environment conversion/allocation |
| Build comparison | compare_native_builds.py (machine-local historical/experimental material, not distributed): first check scalar/batch/diagnostic results, then alternate queries and locked-gripper/full-model RRTC |

Incremental performance entry point: [benchmarks/voxel_updates.py](../benchmarks/voxel_updates.py). Input is a saved SAPIEN-observation directory with `views.json`, per-view `observation.npz` (RGB, depth, K, T_world_camera, T_world_root, joints), and RGB images. Bridge pixel-center offset is 0.5. The script fuses RGB-D again, filters measured-state geometry, and retains integer voxel identity; `environment.npz.raw` only checks conversion, not tree input.

Fusion is checked against GPU three-column unique for indices, mean colors, and counts. Batch changes use synthetic integer-cell relocation. Five alternating measurements cover GPU differences, incremental transforms, GPU ID mapping, CAPT updates, and full rebuilding of identical voxel sets, comparing states/discrete segments. Outputs are raw JSON/self-contained HTML with input renderings. Synthetic relocation is not physical-action acceptance.

```bash
python libraries/robot/benchmarks/voxel_updates.py path/to/saved_observation \
  --output reports/vamp_batch_point_updates --repeats 5
```

These performance scripts are optional. Maintained regressions use only package `tests/` fixtures, not saved experiment observations.

[benchmarks/environment_cache.py](../benchmarks/environment_cache.py) alternates Robot base creation, same-frame reuse, actual next-frame updates, and payload derivation on saved full pick/place cases against complete preparation/static builds. It records warm 256-state queries and compares every state/motion array. Inputs are views.json RGB-D NPZs, environment.npz payload geometry, and public place_public_observation.json; Pillow is required. `--diagnose` additionally uses installed action tools to compare two input paths on saved failures/saved observed target masks, recording fitter-rejection values without motion/filter-policy changes.

```bash
python libraries/robot/benchmarks/environment_cache.py --case path/to/saved_case \
  --output path/to/lifecycle_report --repeats 5
python libraries/robot/benchmarks/environment_cache.py --case path/to/failed_case \
  --output path/to/failure_replay --diagnose
```

Machine-local `compare_native_builds.py` accepts same-model bindings via `--baseline-dir` / `--candidate-dir`, saves JSON via `--output`, defaults to 21 trials, and retains samples/medians. Initial cloud construction is excluded from query time. Native-environment-reusing SIMD timings are not public end-to-end timings with per-call builds; RRTC comparisons include ordering/scheduling/nearest-neighbor differences, not isolated SIMD arithmetic speedup. Performance varies with input scale/obstacle distribution, without fixed-factor guarantees.

## Public parameters and depth boundaries

`parameters.py` is the lightweight static loader. Robot saves construction-time parameters; `get_parameters()` only deep-copies snapshots. `cameras.depth_ranges` centrally validates robot_config.json metre-valued camera ranges, reused by simulator_bridge at startup. Native model identity excludes camera/sensor settings; depth-range changes need no VAMP rebuild. See [Robot API](robot-api.md#robotget_parameters--robotload_parameters) for loading/copy semantics.

Validation should cover parameter copies, invalid depth, camera FK, attachments, and actual renders, and check that action layers get static parameters only through Robot. Historical validation is archived, not proof that the current version passes.


## Coupled physical joints

`joint_coupling.JointCoupling` validates finite same-type affine URDF mimic dependencies. Cricket emits only independent coordinates; original URDFs retain every physical joint and mimic tag. `MotionPlanning.configuration` accepts reduced vectors/named states or a complete consistent named physical state. Inconsistent measured dependencies are rejected (1e-7 numerical comparison tolerance, not a calibrated actuator tolerance). Batch arrays and plan results remain in published kernel order. `expand_trajectory` explicitly converts every waypoint into full physical order. Locking either dependent or source joint locks the same independent coordinate. CUDA full-tree FK expands both physical fingers; arm serial IK and native sampling stay reduced.

Dependent limits must not narrow source limits in the current kernel adapter. Physical simulation currently supports only sibling mimic joints with multiplier 1 and offset 0, separately from the native affine-kernel adapter and uses the original URDF's fixed tendon, not independent finger commands masquerading as a coupling. Gripper opening remains the neutral arm-plus-normalized-opening control interface; endpoint metadata must satisfy the same coupling.
