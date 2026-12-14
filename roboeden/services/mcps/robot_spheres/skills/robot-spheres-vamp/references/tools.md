# MCP workflow and call shapes

Tool names below belong to MCP server `robot-spheres`; use the actual namespace exposed by the client. Absolute local paths are required. Find the project from `capabilities.project`.

## Inspect and generate

Use the runtime/paths returned by `capabilities` and inspect the expanded URDF before generation. The build adapter supports finite bounded revolute/prismatic joints and same-type affine URDF mimic dependencies with nonzero multipliers and unchanged source limits. Cricket emits independent coordinates; recorded full-state indices, multipliers and offsets expand them to physical joints. Cycles, incompatible types, narrowed source bounds and unsupported joint kinds are rejected. Do not flatten mimic semantics. Preserve fixed joints.

```json
{"tool":"inspect_robot","arguments":{"urdf":"<project>/resources/robots/example/robot.urdf","package_map":{"example_description":"<project>/resources/robots/example/example_description"}}}
```

`package_map` maps a ROS package name to its package root, not its `meshes/` folder. Relative mesh paths resolve against the URDF directory. No xacro execution, remote URI download or visual-to-collision substitution is implicit.

```json
{"tool":"start_spherization","arguments":{"urdf":"<project>/resources/robots/example/robot.urdf","package_map":{},"options":{"spheres_per_collision":16,"certificate_edge_m":0.001,"repair_margin_m":0.0001,"evaluation_samples":10000,"evaluation_seed":20261009},"timeout_seconds":3600}}
```

Foam medial fits an initial budget such as 8 or 16 spheres **per collision element**, aggregates multiple elements per link, repairs outer surface gaps and writes independent samples/sections. If importing Foam/MorphIt/cuRobo/manual spheres, add `initial_spheres_json`; `options.repair=false` then checks without enlarging them. New Foam generation requires repair enabled. Returned `job_id` is asynchronous. Call:

```json
{"tool":"get_job","arguments":{"job_id":"<returned id>","log_tail_chars":3000}}
```

Poll at sensible intervals while doing independent work; do not call `start_*` repeatedly to poll. Terminal states are `succeeded`, `failed`, `cancelled`. `succeeded.result.model_dir` is the immutable candidate directory. Native crashes, subprocess errors, cancellation and timeouts do not constitute a validated model. Logs and partial artifacts remain available for diagnosis.

Candidate files:

For grasping links, add `options.inner_links=[<actual hand/finger/pad links>]` and `inner_margin_m=0.00001`, and provide an inscribed `initial_spheres_json`. Surface repair applies only outside these links. Read `certificate.policy_certified` and `inner_containment`; `surface_certified` intentionally remains false for mixed models. Build accepts the explicit mixed policy and retains its measured undercoverage. Refinements must explicitly preserve `inner_links`. Full inner fitting is not performed by Foam.

- `manifest.json`: source URDF/assets hashes, parameters, source joint metadata, candidate hash.
- `spheres.json`: full list of `{"link":"name","spheres":[[x,y,z,r],...]}` records.
- `robot_spheres.urdf`: original visual/joint/inertial XML with collision replaced by balls.
- `certificate.json`: surface check, repaired radii and fixed-assembly support scope.
- `quality.json`: fresh exposed surface/interior misses and sampled rigid-component volumes.
- `sections.png`, `sections_2.png`, …: per-link orthogonal mesh/sphere sections including fixed-neighbor spheres. These are sections, not silhouette projections.

## Manual edits and pruning

Copy `spheres.json` to an external candidate-edit path, then edit complete records. Preserve all original collision links and at least one positive-radius ball per link. Do not change names, frames or units. A link may have several original collision elements but only one aggregated sphere record.

```json
{"tool":"start_refinement","arguments":{"model_dir":"<candidate dir>","override_json":"<absolute edit.json>","options":{"repair":false,"prune_fixed":false,"evaluation_samples":20000,"evaluation_seed":99201}}}
```

A succeeded **job** may contain `surface_certified=false`; this is a diagnostic result, not approval to use the model. Read that flag and the exposed miss counts. If local repairs are acceptable, submit another candidate with `repair=true`, preserving `inner_links` and repairing only outer links. `prune_fixed=true` is available only for fully outer models; removal includes surface checks and is followed by independent solid samples. It can be slow because multiple candidate deletions are checked. Never assume a pruned model is safe before reading its diagnostics.

## Workspace evaluation

```json
{"tool":"start_workspace_evaluation","arguments":{"model_dir":"<candidate dir>","end_effector":"tool_link","srdf":"<runtime/resources/robots/example/robot.srdf>","exclusion_policy":"rigid_only","samples":8192,"seed":48123,"voxel_m":0.05,"fixed_joints":{"left_finger_joint":0.03,"right_finger_joint":-0.03},"scenes":[{"name":"table","planes":[{"normal":[0,0,1],"offset":0,"ignored_links":["fixed_base_link"]}]},{"name":"narrow_cell","planes":[{"normal":[0,0,1],"offset":0,"ignored_links":["fixed_base_link"]},{"normal":[1,0,0],"offset":-0.2},{"normal":[0,1,0],"offset":-0.25},{"normal":[0,-1,0],"offset":-0.25},{"normal":[0,0,-1],"offset":-0.75}]}]}}
```

These numeric values and finger signs are examples, not robot-independent defaults. Inspect the actual frame/model/task before choosing them. Each plane defines an allowed root-frame halfspace `normal · point >= offset`; normals are normalized internally with the offset scaled accordingly. `ignored_links` is an explicit plane-specific contact exception and must be identical for all candidates. Do not exclude an entire moving link just to improve a score.

`open_mesh_reference="convex_hull"` explicitly opts into a conservative validation enclosure for non-watertight collision meshes. Source geometry is unchanged; the report records each enclosure and vertex containment check. Losses and unsafe accepts then refer to that conservative surrogate, not exact original solids. The default rejects open reference meshes.

Result links `workspace.json`, `workspace.png`, and `states.npz` in the evaluation job. Compare candidates only when `comparison_fingerprint` matches. Both source geometry and sampling/collision/scene protocol enter that fingerprint; the candidate's spheres do not. A different final seed intentionally has a different fingerprint, so evaluate both baseline and selected model on that new seed.

## Generate and compile

```json
{"tool":"start_vamp_build","arguments":{"model_dir":"<selected dir>","end_effector":"tool_link","class_name":"ExampleRobot","srdf":"<absolute robot.srdf>","simulator_joint_order":["joint_1","joint_2"],"optimization":"O1","validation_states":100,"timeout_seconds":3600}}
```

Provide every physical active joint, including dependent mimic joints, in `simulator_joint_order`, or omit it to use XML order. Kernel joint names contain only independent coordinates; use the recorded affine expansion rather than assuming a permutation. The resulting `joint_order.json` maps that order to the actual Cricket order. `O1` is a fast iteration choice; benchmark/release candidates may use `O3`. Compare runtimes at the same flags and hardware. Tool-generated validation measures correctness and compile time, not a statistically controlled throughput benchmark.

Use an explicit EEF, unique C++ class and reviewed SRDF/exclusion policy. Default `rigid_only` excludes fixed assemblies; `adjacent` also excludes directly connected links and is opt-in. Finite random samples do not justify “never colliding” exclusions. Investigate zero-valid-state warnings: intended adjacent contacts, wrong geometry or a wrong root must not lead to disabling all collisions.

The build generates `robot.hh` and a standalone C++ FK/collision harness, compares FK against independent NumPy kinematics, checks self/environment flags and records joint order. Require a succeeded job and inspect the report. The harness does not enforce external stdin bounds; application callers validate limits/couplings. The target is x86 AVX2/FMA.

Each build is isolated. It does not edit VAMP's CMake module lists or overwrite installed Python bindings. It produces a real standalone executable with no Pinocchio, Foam, SAPIEN or planner runtime dependency; VAMP/Eigen/pdqsort headers are compile-time dependencies.

## Standalone gripper

```json
{"tool":"extract_subrobot","arguments":{"model_dir":"<full robot candidate>","root_link":"actual_gripper_root","output_stem":"gripper"}}
```

This writes `gripper_source.urdf`, `gripper_seed_spheres.json`, and `gripper_attachment.json` beside the original URDF. The source keeps the selected root and all descendants, excludes the incoming arm joint, and retains original link-local sphere coordinates. Then call `start_spherization` with the returned source and seed JSON, `start_vamp_build` with a separate class such as `ExampleGripper`, and publish with `output_stem="gripper"`. Remove absent-link exclusions from an input SRDF before using it for the subtree.

Independently certify/evaluate the extracted seed before its final build; coverage supplied by removed arm links is unavailable. The extracted root is identity in its own model. Zero-active-joint rigid tools are unsupported by this adapter; do not invent a dummy DOF.

If a coupling crosses the subtree boundary, extraction rejects it. It does not bake mimic joints, convert to one scalar opening, or invent mobile-base coordinates. For world collision queries, compute the extracted root pose using the full robot's FK.

## Output layout

The source package and resolvable assets belong in `<project>/resources/robots/<robot>/`; copy external inputs there without moving the user's originals. Final artifacts are beside the source URDF:

| Scope | Files |
|---|---|
| Robot | `robot_spheres.urdf`, `robot_spheres.json`, `robot_vamp.hh`, `robot_vamp.json`, `robot_rebuild.sh`, `robot_vamp_build/` |
| Extracted gripper | `gripper_source.urdf`, corresponding sphere/model/header/metadata/rebuild files, and `gripper_attachment.json` relating it to the full robot |

`output_stem` changes output prefixes. VAMP source lives at `<project>/third_party/vamp/`; publication can sync the final header to `src/impl/vamp/robots/<module_name>.hh`. Candidates, logs, section images and failed runs stay in job directories; successful bundles are immutable.

## Carried-object collision policy

Before publishing native bindings, set `attachment_collision.ignore_gripper=true` and the verified `gripper_root_link` in `robot_config.json`. This excludes attachment contact with the entire URDF gripper subtree (palm, fingers and tips) in scalar and SIMD kernels.

Retain gripper/environment, attachment/environment and attachment checks outside that subtree. Do not remove spheres, relax ordinary SRDF self-collision pairs, disable simulator contacts or shrink the carried object. The resolved subtree is part of build identity; policy/subtree changes require rebuilding. Direct Cricket-header consumers must implement the same rule explicitly; headers do not inherit the binding policy.

Before delivery, with otherwise valid states:

- Isolate attachment contact with every geometric gripper link and require acceptance.
- Place the same geometry in the environment and require rejection; also reject attachment/arm and attachment/environment collisions.
- Check full-robot and standalone-gripper scalar/SIMD batches, including a tail batch, and exercise carried-object planning.

Use actual robot links and joint mapping. FR3 examples are [test_attachment_policy.py](../../../../../../../runtime/libraries/robot/tests/test_attachment_policy.py) and [test_simd_collision.py](../../../../../../../runtime/libraries/robot/tests/test_simd_collision.py); they do not substitute for a new robot's checks.

## Publish and rebuild

```json
{"tool":"publish_robot","arguments":{"model_dir":"<selected candidate>","build_job_id":"<succeeded build id>","output_stem":"robot","sync_vamp_header":true}}
```

The original source URDF and standard `robot_config.json` must already be inside this project's `runtime/resources/robots`; register `output_stem` in `models`. Publication returns a job ID: poll `get_job` until success. It stages sphere URDF/header/metadata, computes the global filtering reserve, compiles and verifies native Python bindings, then commits the files and config. `binding_optimization` accepts `"0"` through `"3"` (default `"1"`); `timeout_seconds` defaults to 7200. Default publication is no-clobber. If the user explicitly requested replacement, pass `replace_existing=true`; source/module/class identities must match and write errors roll back prior files. Legacy C ABI adapters still need their own rebuild. Compilation does not imply that workspace quality was evaluated: independently inspect task-specific quality before selection.

After publication:

```bash
bash "${PROJECT:?}"/resources/robots/"${ROBOT_ID:?}"/robot_rebuild.sh
bash "${PROJECT:?}"/resources/robots/"${ROBOT_ID:?}"/gripper_rebuild.sh
```

The rebuild script enters the existing SAPIEN Python environment, regenerates Cricket output from the frozen model/SRDF, compiles and verifies FK/collision, then compiles and checks native Python bindings through the same publication transaction. Only after both checks succeed does it replace the final artifacts and `robot_config.json`. It preserves the profile's binding optimization level. Binding API and restoration commands are documented in the motion planning package README.
