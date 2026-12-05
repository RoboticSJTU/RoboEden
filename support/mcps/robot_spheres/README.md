# Robot Spheres MCP

Local stdio MCP for generating, editing, and validating sphere collision models from expanded URDF, evaluating coverage/workspace, and building Cricket/VAMP kernels and native bindings. Use for new robots or explicitly requested regeneration; routine collision, grasping, and planning use published models directly.

| Current task | Entry point |
|---|---|
| Full new-robot integration | [roboeden-add-robot](../../skills/roboeden_add_robot/SKILL.md) |
| Generate/refine collision models | [robot-spheres-vamp](skills/robot-spheres-vamp/SKILL.md); read its key constraints first |
| Tool parameters and publishing workflow | [Tool reference](skills/robot-spheres-vamp/references/tools.md); actual MCP schema is authoritative |
| Install/register/check service | [Installation and MCP registration](#installation-and-mcp-registration) |
| Rebuild existing models / direct calls | [Rebuild](#rebuilding-final-headers) / [C++](#standalone-collision-calls) / [Python](#native-python-bindings) |
| Maintain and validate service | [Validation records](#validation-records) |

Grasping parts are inscribed; other parts enclose geometry. Mixed models must pass `policy_certified` and report undercoverage. Do not enlarge grasping spheres merely to obtain enclosure certification. See the [refinement reference](skills/robot-spheres-vamp/references/optimization.md) for full geometry conditions and visual acceptance.

## File Conventions

See the [robot configuration specification](../../../resources/robots/README.md#4-final-layout-and-acceptance) for final files and model/binding fields. Candidates, images, and logs stay in `runs/support/robot_spheres/`. Successful bundles are immutable in place; publishing does not overwrite existing models by default.

Wait for publishing's long-running job to succeed: it validates models, generates self-filter compensation, and builds native bindings before committing files. Failures preserve prior releases. Serialize whole-robot/gripper publications for a robot. See the [publishing reference](skills/robot-spheres-vamp/references/tools.md#publish-and-rebuild) for parameters and replacement behavior.

See [build instructions](../../../third_party/robot_spheres/README.md) for Foam/Cricket/pdqsort. VAMP sources are in `third_party/vamp/`. Production tools do not depend on experiments.

## MCP Tools

| Tool | Purpose |
|---|---|
| `capabilities` | Environment, executables, supported scope, directory conventions |
| `inspect_robot` | URDF topology, collisions, resource paths, input joint order, build restrictions |
| `start_spherization` | Foam generation or sphere-JSON import, local repairs, coverage checks, sampling, and cross-sections |
| `start_refinement` | Full sphere-JSON edits: add/remove/move/resize spheres and remove fixed-component redundancies |
| `start_workspace_evaluation` | Paired source-mesh/sphere-model static workspace, configuration loss, and missed collisions |
| `start_vamp_build` | Cricket generation, actual C++ compilation, independent FK/collision validation, and joint-index mapping |
| `get_job` / `cancel_job` | Query/cancel background jobs; retain logs and failed artifacts |
| `extract_subrobot` | Extract independent gripper or other subtrees, preserving subtree joints and original link-local sphere coordinates |
| `publish_robot` | Return final URDF, JSON, headers, and rebuild entry points with matching validation hashes to the robot directory |

See [tool reference](skills/robot-spheres-vamp/references/tools.md) for complete examples and [refinement reference](skills/robot-spheres-vamp/references/optimization.md) for objectives and acceptance criteria.

After receiving `job_id`, poll `get_job` until `status=succeeded`. Generation/edit success means only the operation finished; also inspect `quality` and the applicable certificate: `surface_certified` for fully enclosing models, `policy_certified` for mixed inscribed/enclosing models. Build tools reject candidates that fail the applicable geometric policy. Each job uses an independent process group with a 10–7200-second timeout, default 3600 seconds. Cancellation/timeout terminates that job and its native children. Arbitrary shell commands are not accepted.

## Support and Limitations

- Supports mesh / box / cylinder / sphere, multiple collisions per link, mesh scale, collision origin, and `package://` paths with explicit `package_map`.
- Sphere coordinates are link-frame `[x,y,z,r]`, in metres. Historical absolute mesh paths under an identically named `resources/robots/<robot_id>` resolve against the current robot directory and are checked against original hashes; assets outside it must still be supplied at recorded locations.
- Spherization preserves joint XML. Current VAMP build/workspace adapters accept only fixed-base trees with finite limits and independent one-dimensional revolute/prismatic joints. continuous/mimic/floating/planar joints and zero-DOF rigid tools fail explicitly rather than silently changing semantics.
- By default, self-collision exclusions cover only fixed-connected components. Additional directly adjacent exclusions require explicit `adjacent` selection or reviewed SRDF. Specify intended gripper contacts per model; do not copy Panda exclusions to other robots.
- Geometry certificates check original triangle-mesh surfaces and persistent coverage of fixed-connected components using float64. They do not certify complete solids, arbitrary motion paths, or interval-arithmetic error. Solid interiors receive separate finite sampling. Cylinder/sphere primitive mesh references use enclosing approximations; single-sphere analytic containment is checked separately.
- Fixed-neighbor spheres may cover local missing points. Full-joint-domain coverage proofs for general moving neighbors are not packaged as generic tools. A single image cannot justify ignoring holes exposed by motion.
- Workspace uses source-mesh Coal BVH self-collision, complete-containment checks, and half-space environment constraints. It reports static end-effector position voxels over shared joint samples, not continuous/connected/fixed-orientation workspace or general evaluation of arbitrary object-mesh scenes.
- `start_vamp_build` emits standalone C++ headers and validators for x86 AVX2/FMA; default `O1`, optional `O3`. `publish_robot` then compiles/validates native Python bindings before completing publication.
- Initial tests encountered native import crashes in independent Python workers inheriting local ROS/Python 3.10 library paths. Current MCP workers clear `LD_LIBRARY_PATH` and limit BLAS/OpenMP threads; complete tests passed. Failures still retain diagnostics and are not geometric results. Cricket/Coal use existing native dependencies' RPATH.

## Current FR3 Delivery

See [FR3 production artifacts](../../../resources/robots/fr3_real/README.md) for current sphere counts, model files, frame/joint conventions, and quality evidence. Service documentation does not maintain historical model copies. Runtime configuration enters through [robot_config.json](../../../resources/robots/fr3_real/robot_config.json).

The independent gripper root is identity in its own model. World queries require the gripper-root pose from full-robot FK, not the whole-robot base pose. Preserve both original finger joints; callers check actual limits and coupling.

## Rebuilding Final Headers

Run from the repository root only when explicitly rebuilding existing sphere-model headers. Routine precompiled-module use does not need this:

```bash
bash resources/robots/fr3_real/robot_rebuild.sh
bash resources/robots/fr3_real/gripper_rebuild.sh
```

Scripts load existing `support/functions/activate.sh`, read the final published snapshot, rerun Cricket, compile standalone validators, execute FK/collision checks, compile/validate native Python bindings, then update headers, build snapshots, and configuration through the publication transaction. Compilation/validation failures preserve prior releases. Source/asset/sphere changes invalidate hashes; generate/evaluate/publish a new candidate rather than bypass validation.

Inspect actual compilation options, timing, and maximum errors in:

```text
resources/robots/fr3_real/robot_vamp_build/compile_command.json
resources/robots/fr3_real/robot_vamp_build/build_report.json
resources/robots/fr3_real/gripper_vamp_build/build_report.json
```

## Standalone Collision Calls

Project programs may directly include `resources/robots/fr3_real/gripper_vamp.hh` without linking SAPIEN, Pinocchio, Foam, or a planner:

```cpp
#include "resources/robots/fr3_real/gripper_vamp.hh"
using Robot = vamp::robots::FR3RealGripper;
constexpr auto W = vamp::FloatVectorWidth;
Robot::ConfigurationBlock<W> q;
q[0] = vamp::FloatVector<W>(0.035f);
q[1] = vamp::FloatVector<W>(0.035f);  // FR3 runtime fingers are independent.
vamp::collision::Environment<float> environment;
// Obstacle centers must already be in the fr3v2_1_grasp frame.
environment.spheres.emplace_back(0.0f, 0.0f, 0.05f, 0.01f);
bool free = Robot::fkcc<W>(
    vamp::collision::Environment<vamp::FloatVector<W>>(environment), q);
```

`fkcc=true` means collision-free. It does not check input joint limits/gripper coupling; the application must. Include paths: repository root, `third_party/vamp/src/impl`, `third_party/robot_spheres/vendor/pdqsort`, `$NATIVE_PREFIX/include/eigen3`. Options: `-std=c++17 -mavx2 -mfma`. More complete, actually compiled examples are in each `*_vamp_build/collision_check.cpp`. Explicit rebuilds generate executables accepting a state count and joint values in kernel order, returning three collision decisions, sphere FK, and EEF matrices.

## Native Python Bindings

Both `publish_robot` and `*_rebuild.sh` use the [motion planning package](../../../libraries/robot/README.md) to compile native bindings, check imports/FK/end-effector transforms/collision interfaces, then commit production files. They reuse upstream VAMP nanobind sources instantiated for published robot headers without modifying the existing `vamp` installation.

Development build caches reside in `resources/robots/<robot_id>/vamp_python/`; bundled FR3 distribution bindings are in `native/linux-x86_64-cp311/`. Configuration determines actual loading locations, registered in `robot_config.json.python_bindings`. Changed models, binding sources, dependencies, or Python ABI produce new builds; identical builds reuse caches. Runtime planning does not compile. Bundled robots use supplied precompiled modules. Rebuild explicitly only after model changes or environment incompatibility:

```bash
source support/functions/activate.sh
python -m robot_spheres_mcp.python_bindings resources/robots/fr3_real
```

Whole-robot and independent-gripper models compile into that robot's independent extension. Each robot has its own module and nanobind domain. See the [API documentation](../../../libraries/robot/README.md) for details, gripper-locking parameters, and native capability boundaries.

## Installation and MCP Registration

First prepare the service using the [shared installation entry point](../../../docs/installation.md#4-robots-stage-deployment-and-isolation). Model generation additionally requires the [Foam/Cricket toolchain](../../../third_party/robot_spheres/README.md). Reuse existing environments. This is only a Codex registration example:

```bash
source support/functions/activate.sh
codex mcp add robot-spheres \
  --env "ROBOT_SPHERES_PROJECT=$PWD" \
  --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 --env LD_LIBRARY_PATH= \
  -- "$CONDA_PREFIX/bin/python" -I -m robot_spheres_mcp.server
codex mcp get robot-spheres
```

Existing environments contain dependencies. Fresh environments first need Python dependencies declared in `pyproject.toml` and Foam/Cricket/Coal development dependencies from the [production toolchain build path](../../../third_party/robot_spheres/README.md). Override paths with `ROBOT_SPHERES_PROJECT` / `ROBOT_SPHERES_TOOLCHAIN` / `ROBOT_SPHERES_VAMP` / `ROBOT_SPHERES_NATIVE` / `ROBOT_SPHERES_JOBS`; do not hardcode current-machine absolute paths in application code.

Other MCP clients may use [mcp.json](mcp.json). Follow the [official OpenAI MCP documentation](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) for registration. MCP and skill install independently without a plugin wrapper.

## Validation Records

```bash
source support/functions/activate.sh
python support/mcps/robot_spheres/tests/smoke_stdio.py --output runs/support/robot_spheres/acceptance
```

This uses a real MCP handshake to test a non-Panda branching robot: resource resolution, multiple collisions, scale/origin, four geometry types, actual Foam generation, compilation/FK/collisions, workspace evaluation, invalid-edit rejection, cancellation, and mimic detection. Input XML joint order is `z_joint,a_joint`, while Cricket order is `a_joint,z_joint`, demonstrating why index mapping is required.

The script writes `smoke_results.json`, fixtures, and jobs under the selected new `--output` directory. Omit the option to allocate a unique directory under `runs/support/`; existing results are never overwritten. Legacy one-off publishing scripts were removed; current example artifacts are authoritative in `resources/robots/fr3_real/`. Use rebuild scripts or new prefixes routinely. `tests/test_publish_replacement.py` covers replacement and rollback.

`tests/validate_publication.py` is the production-publication validation entry point and rechecks current standard files each time. Kernel/sphere FK and collision consistency does not establish sphere coverage of original solids. Published manifests, certificates, and quality metadata govern coverage and inscribed policies.
