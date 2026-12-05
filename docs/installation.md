# Complete RoboEden installation

Entry skill: [roboeden_install](../support/skills/roboeden_install/SKILL.md). Full inventory: [install.toml](../support/config/install.toml). Run all commands at the repository root using Python 3.11. Installing software, obtaining model licenses, validating runtime operation, and validating tasks are four separate outcomes.

## 1. Prerequisites on a clean host

The supported baseline is Linux x86_64 / CPython 3.11 / NVIDIA CUDA + Vulkan. Built-in native robot libraries also require AVX2/FMA/BMI2, glibc ≥ 2.32, and GLIBCXX_3.4.29. Rebuild incompatible targets through robot onboarding rather than bypassing checks. Allow space for environments, source, at least approximately 20 GB of models, and runtime output.

Ubuntu system dependencies (administrative privileges required; inspect existing installations first):

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates build-essential cmake ninja-build \
  pkg-config libeigen3-dev ffmpeg bubblewrap libvulkan1 vulkan-tools \
  libgl1 libegl1 libglib2.0-0 libx11-6 libxi6 libxrender1 libxfixes3 \
  libxkbcommon0 libsm6 libice6 libgomp1 xvfb xauth
nvidia-smi
vulkaninfo --summary
```

Install NVIDIA drivers appropriate for the GPU/system, supporting the main environment's CUDA 12.6. Do not automatically replace drivers on shared GPU hosts. Without working Vulkan, SAPIEN image acceptance cannot pass. Main-environment wheels do not require a global CUDA toolkit; SAM3D C++/CUDA extensions install a toolkit in their own environment.

Install [Miniforge](https://github.com/conda-forge/miniforge#install), verify the installer against the platform release checksum, and initialize the shell. Reuse existing Conda/Mamba rather than reinstalling it.

```bash
git clone https://github.com/Applesoups/RoboEden.git
cd RoboEden
conda create -n roboeden-bootstrap python=3.11 pip -y
conda activate roboeden-bootstrap
unset PYTHONPATH LD_LIBRARY_PATH
```

The isolated Stage 1–3 agents and Stage 3 planner use the host Codex CLI. Install through the [official entry point](https://developers.openai.com/codex/cli/) and, for the native Codex backend, run `codex login` once on the trusted host. For a custom Responses endpoint configure the [global API profile](../README.md#start-with-planning) instead; do not log into ChatGPT for that mode. The networked stage launcher supplies the existing login to the agent without copying the host profile. Access to the configured model is required; API authorization is not a pip dependency. Never write tokens into the repository or logs.

## 2. One complete software installation plan

```bash
python support/functions/install.py plan --profile all
python support/functions/install.py install --profile all --output runs/install/new-install/software
```

The default prefix is `~/.local/share/roboeden/envs/`; override it with `--env-root "$ROBOEDEN_ENV_ROOT"`. For existing environments, select only the required `--profile main sam3d blender native` entries. Review the plan first and do not overwrite checkouts with mismatched source versions. The script stops on the first failed command and reuses existing environments on rerun. Use a new `--output` directory for each attempt; without it, installation creates a unique directory under `runs/install/`. It does not start services/tasks or modify global MCP registrations.

| Profile | Complete contents |
|---|---|
| `main` | Torch 2.7.1 / torchvision 0.22.1 cu126, SAPIEN 3.0.3, NumPy 1.26.4; eight shared libraries and the reconstruction perception package, capture functions/MCP, reconstruction functions/MCP, Stage 3 action_tools/library_mcp, asset_conversion/robot_spheres MCP, SAM3/GraspGenX, and direct dependencies of retained workflows |
| `sam3d` | Separate Torch 2.5.1 / torchvision 0.20.1 / torchaudio 2.5.1 cu121; CUDA toolkit, pinned SAM3D source, Kaolin/PyTorch3D/spconv/xformers, MoGe/utils3d/gsplat, Open3D/xatlas/meshoptimizer, and reconstruction worker |
| `blender` | Separate bpy 4.2.23 converter; mcp-for-blender 2.2.4; checksum-verified Blender GUI 4.5.1 download, matching addon, dedicated Xvfb, and deployment.json; independent configuration that does not occupy existing editing sessions |
| `native` | Conda native environment, pinned Foam/Cricket/Coal, and build dependencies; supports generating/validating models from new URDFs. Built-in robots need no recompilation for runtime use, but complete installation includes this development chain |

Sources are pinned in [sources.json](../third_party/sources.json). Modified VAMP is distributed directly; see [sources and build](../third_party/robot_spheres/README.md) for the native toolchain. LIBERO/VGGT/Depth-Anything/RGB-only are no longer installed.

SAM3 inference requires `pycocotools`; Foam generation requires `xmltodict`. Their owning packages declare these dependencies, and `runtime-constraints.txt` pins the tested versions. Package metadata checks alone do not exercise these import paths; actual acceptance remains required.

SAM3D's DINOv2 code is a separate pinned source checkout, restored by the main/SAM3D plans and readable only by Stage 2. The adapter explicitly sets local-source loading and disables separate pretrained-weight downloads; SAM3D checkpoints already contain the DINO parameters. Neither a populated host Torch Hub cache nor a network connection substitutes for this deployment. Reused auxiliary environments must also have the declared source restored and checked.

SAM3D upstream requirements mix training/cloud/notebook dependencies; do not run `pip install .` in the main environment. The worker explicitly loads pinned source. Actual inference dependencies are maintained in [sam3d-requirements.txt](../stages/reconstruction/functions/scene_assets/scripts/sam3d-requirements.txt) and installation scripts; MoGe/utils3d declared dependencies must also be satisfied. `TORCH_CUDA_ARCH_LIST` detects actual GPUs by default. Explicitly set it for cross-compilation; do not assume 8.9. The installer runs `pip check` without ignoring errors. Kaolin's Warp dependency is pinned to a checksum-verified CUDA 12 wheel to avoid a default distribution requiring newer drivers, following [NVIDIA installation guidance](https://nvidia.github.io/warp/v1.18/user_guide/installation.html).

To reuse a downloaded GUI, run `support/mcps/blender/install.py --directory ... --blender "$BLENDER_BINARY"` in Blender Python. `bpy` performs format conversion only; mesh editing must use Blender MCP. Prefer system Xvfb. If absent, the installer downloads APT packages and unpacks them into the deployment directory without sudo or system changes, retaining package hashes and dynamic-dependency checks. Use `--xvfb` for an existing executable. On non-APT systems, install Xvfb first.

### Stage 2 CuACD collision generation

New Stage 2 collision resources use **CuACD 0.1.0 default**, installed in the
**main** environment, not SAM3D or Blender Python. The reconstruction package's
`simulation` extra pins it, so `install.py --profile main` includes it through
the declared package inventory. On an existing main environment, install only the
missing dependency without upgrading shared environments:

```bash
python -m pip install 'cuacd==0.1.0'
python -m pip check
```

For a standalone Stage 2 package installation with its declared dependencies:

```bash
python -m pip install -e 'stages/reconstruction/functions/scene_assets[preparation,simulation,test]'
python -m pip install -e stages/reconstruction/mcps/scene_assets
```

The [official CuACD wheels](https://github.com/eliphatfs/cuacd) require an NVIDIA
GPU/driver and ship precompiled kernels. CuACD itself needs no separate CUDA
toolkit, PyTorch, OptiX, weights or network access at generation time. Do not
replace a host driver as an implicit installation step. The package is licensed
LGPL-2.1-or-later. Retained source-asset/robot authoring utilities may still use
their own CoACD dependency; they are not the Stage 2 generator and are unchanged.

`doctor` and Stage 2 MCP capabilities check package presence only. Validate actual
GPU generation and PhysX cooking in a fresh output directory using synthetic
fixtures, never by replacing an existing source scene or robot:

```bash
python stages/reconstruction/functions/scene_assets/tests/smoke_collision.py \
  --output runs/install/cuacd-smoke-new
```

For production Stage 2 acceptance, repeat the same smoke in its isolated launcher
without `--network`, with the actual Blender deployment found during inventory:

```bash
RUN="$PWD/runs/reconstruction/install-cuacd-new"
DEPLOY="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/../blender/deployment.json"
python support/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/stages/reconstruction/functions/scene_assets/tests/smoke_collision.py" \
  --output "$RUN/cuacd-smoke"
```

Inspect `smoke.json`: it must report actual CuACD default execution and cooking of
the box/annulus, including preservation of the synthetic annulus bore. An import
or tool discovery is not GPU acceptance. The fixed allocator starts at 2 GiB and
retries once at 8 GiB only for pool/scratch OOM; geometry parameters do not change.
If either allocation fails, report it rather than switching backends. This smoke
does not establish real-object cavity fidelity, robot grasping or autonomous task
success. See [Stage 2 collision generation](../stages/reconstruction/functions/scene_assets/docs/collision-generation.md)
for coordinates, output receipts, CLI/MCP usage and runtime file-limit handling.

## 3. Weights: licenses, pinned versions, and verification

Activate the main environment:

```bash
conda activate "$HOME/.local/share/roboeden/envs/roboeden-main"
python support/functions/bootstrap_sources.py --check
```

### SAM3 and GraspGenX

Obtain Hugging Face access to `facebook/sam3` and log in first. Report missing access as a blocker rather than bypassing it. `resources/models/provenance.json` records expected SHA-256 values; GraspGenX pins its repository/revision.

To reuse resources, first set `SAM3_CHECKPOINT` and `GRASPGENX_MODELS` to actual local files/directories. Resolve relative paths from the repository root.

```bash
python support/functions/prepare_models.py --sam3 "$SAM3_CHECKPOINT" \
  --graspgenx "$GRASPGENX_MODELS"
```

Download from scratch (using the HF cache, still verifying hashes afterward):

```bash
python - <<'PY'
import json,subprocess,sys
from pathlib import Path
from huggingface_hub import hf_hub_download,snapshot_download
p=json.loads(Path('resources/models/provenance.json').read_text())
sam=hf_hub_download('facebook/sam3','sam3.pt')
grasp=snapshot_download(p['model_repo'],revision=p['model_revision'],allow_patterns=list(p['files']))
subprocess.run([sys.executable,'support/functions/prepare_models.py','--sam3',sam,'--graspgenx',grasp],check=True)
PY
```

Even if the SAM3 download entry changes, its contents must match the recorded hash or be rejected.

### SAM3D and MoGe

Accept the `facebook/sam-3d-objects` model license and ensure authenticated HF access first.

```bash
python support/functions/prepare_reconstruction_models.py --download
# Or reuse existing resources:
# Set SAM3D_MODELS (directory containing pipeline.yaml) and MOGE_CHECKPOINT first.
python support/functions/prepare_reconstruction_models.py \
  --sam3d "$SAM3D_MODELS" --moge "$MOGE_CHECKPOINT"
```

Pinned revisions and per-file hashes are in [reconstruction-models.json](../support/config/reconstruction-models.json). Export only the complete required configuration/checkpoints. Prepare MoGe before runtime; workers do not download implicitly. Weights and downloaded third-party source are not committed. Links may point only to declared resources, not entire external projects.

## 4. Robots, stage deployment, and isolation

Published models/headers/native receipts under `resources/robots` form one verified closure. Do not rewrite hashes to bypass incompatibility or regenerate the published sphere models. For a new robot, use [roboeden_add_robot](../support/skills/roboeden_add_robot/SKILL.md); configuration, models, command order, gripper, cameras, and validation are all required. Resources do not replace a real-robot backend.

Generate an MCP profile for one stage:

```bash
python support/functions/manage_mcps.py config --stage reconstruction \
  --run "$PWD/runs/reconstruction/session1" \
  --sam3d-python "$HOME/.local/share/roboeden/envs/roboeden-sam3d/bin/python" \
  --blender-python "$HOME/.local/share/roboeden/envs/roboeden-blender/bin/python" \
  --blender-deployment "$HOME/.local/share/roboeden/blender/deployment.json"
```

The profile is written into the run, not automatically merged into global configuration. MCP discovery does not start the recorder or its owner. For a live Stage 1 run, the recording window starts the owner through the user systemd manager before entering its sandbox; see [Stage 1 startup](../README.md#learn-from-a-scene). capture gets only capture MCP; reconstruction gets scene-assets + conversion + mandatory Blender MCP; task_development gets only the existing product skill MCP; peripheral onboarding uses the support profile. Blender runs inside the same stage sandbox through private Xvfb/network, not a fully privileged host connection. All formal-agent shell/file tools must share the restrictions; see [architecture and startup](architecture.md).

Private source scenes live in `simulation_human` with their retained source-resource closure. Host startup generates public `capture_config.json` and an independent robot calibration snapshot. capture uses these without mounting source configuration or scene_control. Real-camera deployments use equivalent public configuration without depending on this simulation directory.

## 5. Layered acceptance

**A. Complete software and resource inventory**

```bash
python support/functions/doctor.py --output runs/install/doctor.json
python -m pip check
python support/functions/manage_mcps.py check --stage capture --run runs/install/capture
# Run Stage 2 protocol checks in its sandbox; maintained dependencies must already be installed in the current main environment.
RUN="$PWD/runs/reconstruction/install-check"
DEPLOY="$HOME/.local/share/roboeden/blender/deployment.json"
python support/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/support/functions/manage_mcps.py" check --stage reconstruction --run "$RUN" --blender-deployment "$DEPLOY"
python support/functions/manage_mcps.py check --stage support --run runs/install/support
```

doctor supports `--main-python/--sam3d-python/--blender-python` for existing environments with different names and `--blender-deployment` for the corresponding editing deployment. It also checks Blender/MCP/Xvfb executables, addon hashes, and Xvfb dynamic dependencies without starting services. It verifies only imports, metadata, and resource presence; it does not replace B/C.

**B. Packaging, maintained tests, and actual basic computation**

```bash
python support/functions/verify_wheels.py --output runs/install/wheels
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests libraries/runtime/tests \
  libraries/robot_interface/tests libraries/inference_runtime/tests stages/capture/functions/tests \
  stages/reconstruction/functions/scene_assets/tests \
  stages/reconstruction/skills/rgbd_scene_assets/tests --import-mode=importlib -q
python support/functions/verify_installation.py --perception --output runs/install/runtime.json
```

The final command actually exercises published-robot FK/collision/planning, SAPIEN RGB-D, grasping, and SAM3. Compilation during acceptance is prohibited. Coordinate first if the GPU is busy; do not preempt or terminate other people's services. Without models/GPU, omit `--perception` and explicitly mark SAM3 unverified.

**C. Independent reconstruction, conversion, and native onboarding**

Use a visually reviewed single-object installation image under a dedicated `runs/capture/<id>/` input directory. It is an installation fixture, not a completed capture campaign. Set `SAM3D_PREFIX` and `BLENDER_DEPLOY` to the actual auxiliary environment and Blender deployment found during inventory. Run the real generation inside Stage 2 with no `--network`:

```bash
export ROOT="$PWD"
export SAM3D_PREFIX="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/roboeden-sam3d"
export BLENDER_DEPLOY="${ROBOEDEN_BLENDER_DEPLOYMENT:-$HOME/.local/share/roboeden/blender/deployment.json}"
export RUN="$ROOT/runs/reconstruction/new-install-sam3d"
python support/functions/bootstrap_sources.py --only dinov2 --check
python support/functions/launch_stage.py --run "$RUN" --input "$REVIEWED_OBJECT_IMAGE" \
  --environment "$SAM3D_PREFIX" --blender-deployment "$BLENDER_DEPLOY" reconstruction -- \
  env SCENE_ASSETS_SAM3D_PYTHON="$SAM3D_PREFIX/bin/python" \
  python "$ROOT/stages/reconstruction/functions/scene_assets/tests/smoke_sam3d.py" \
  --image "$REVIEWED_OBJECT_IMAGE" --prompt 'Description of the object' \
  --source-frame 'Actual provenance of the installation image' --output "$RUN/smoke"
export ASSET_CONVERTER_PYTHON="$HOME/.local/share/roboeden/envs/roboeden-blender/bin/python"
python support/mcps/asset_conversion/tests/smoke_stdio.py --output runs/install/new-install/conversion
python support/mcps/robot_spheres/tests/smoke_stdio.py --output runs/install/new-install/native
```

Set `REVIEWED_OBJECT_IMAGE` to the repository-root-resolved path of that reviewed image before running; each output directory must be new. The private HOME must start without a Torch Hub cache. SAM3D smoke is an explicitly authorized single-image reconstruction test, not evidence of scene/task success. Multiple segmentation instances stop the test for human selection. Blender MCP must pass the [restricted smoke.py acceptance procedure](../support/mcps/blender/README.md#actual-acceptance), covering query → create/edit → export → independent loading; installed alone is not validated. Native onboarding uses the independent synthetic robot in `support/mcps/robot_spheres/tests/smoke_stdio.py` without replacing published robot artifacts. Full Stage 3 integration uses a run-local product copy, host and session; it does not automatically resume an old campaign. The install profile provides the checked-in seed packages for standalone checks. Do not reinstall each run’s copy into the shared environment: the Stage 3 launcher and the Stage 4 host/planner select their run-local sources explicitly.

## 6. Common failures and completion criteria

- `pip check`: mixed main/SAM3D/Blender versions or stale editable metadata. Locate the affected environment; do not ignore errors with `--no-deps`.
- Missing models/401/403: authorization/network issues; list them explicitly as missing. Resource presence does not prove matching hashes or successful inference.
- CUDA compilation failure: check toolkit, torch CUDA, GPU architecture, and host compiler; do not blindly replace torch in the main environment.
- Vulkan/no images: check drivers, ICD, and container GPU mounts. Software rendering/blank frames do not count as a pass.
- Native hash/ABI failure: preserve published files and the error, then rebuild using a supported toolchain; do not alter receipts to bypass it.
- bwrap unavailable: formal isolated startup fails. Do not use unrestricted fallback or claim anti-cheating isolation is complete.
- Codex starts but tools fail: install a complete, matching Codex CLI release, including `codex-code-mode-host` and `codex-exec-server`. The Stage 1–3 launcher resolves the real executable, mounts only the required package files read-only, enables the Code Mode host for the session, and checks launchability inside the run sandbox. Remove explicit `--disable code_mode_host` or conflicting feature overrides from stage agent invocations. The product planner instead uses direct, allowlisted robot MCP calls; do not enable shell or delegation to compensate for a planner startup error.
- Stage 4 planner prerequisites: the evaluation host checks the local Codex app-server, login and model cache before starting the simulator. Use the existing trusted login, and refresh the model catalog if the configured planner model is missing. Evaluate the selected product unchanged; propagate planner fixes through a new product copy, not by editing an active evaluation snapshot.
- Real robot: target hardware drivers and safety acceptance are still required. Complete installation does not establish real-robot operability.

The final report records "passed / missing / not run" separately for each layer. Claim clean-install acceptance only after actually completing the full procedure in a clean environment; relocating an existing environment is not equivalent.

The project robot is selected once in [robot.toml](../robot.toml); see [selection and run-snapshot rules](robot-selection.md). Installation verification derives the active robot from that pointer. Robot-specific recorded fixtures must match the selected profile; never relabel an old capture to satisfy a new selection.
