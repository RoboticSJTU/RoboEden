# Install RoboEden

For a first run with the published FR3 packs, follow the four steps below in **Bash** from the [cloned repository](../README.md#quickstart). Choose one profile in step 2. Keep the checkout and model files in place after installation.

## 1. Prepare the host

- **System** — Linux x86-64, an NVIDIA driver supporting CUDA 12.6 and working Vulkan. The supplied FR3 binaries require AVX2, FMA, BMI2, glibc ≥ 2.32 and GLIBCXX_3.4.29. Allow about 20 GB for the full model set plus space for environments and runs.
- **Tools** — Initialize [Miniforge](https://github.com/conda-forge/miniforge#install) or an existing Conda installation. Install the full [Codex CLI](https://developers.openai.com/codex/cli/) for either model backend.
- **Model access** — Request access to [SAM3](https://huggingface.co/facebook/sam3). Offline learning also requires [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects).

<details>
<summary>Ubuntu system packages for a fresh host</summary>

Install missing packages with administrator privileges. Check the GPU driver separately.

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs patch curl ca-certificates build-essential cmake ninja-build \
  pkg-config libeigen3-dev ffmpeg bubblewrap libvulkan1 vulkan-tools \
  libgl1 libegl1 libglib2.0-0 libx11-6 libxi6 libxrender1 libxfixes3 \
  libxkbcommon0 libsm6 libice6 libgomp1 xvfb xauth
```

</details>

Check that both GPU commands list the NVIDIA device. Skip `conda create` if `roboeden-bootstrap` already exists with Python 3.11.

```bash
nvidia-smi
vulkaninfo --summary
git lfs install --local
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export ROBOEDEN_ENV_ROOT="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}"
conda create -n roboeden-bootstrap python=3.11 pip -y
conda activate roboeden-bootstrap
```

## 2. Install the software

### Planning profile

Use this profile for the four published scenes, including both learned and online planning. For offline learning or a new robot, skip this block and use the alternative below.

```bash
python roboeden/tools/installation/install.py plan --profile planning
python roboeden/tools/installation/install.py install --profile planning
conda activate "$ROBOEDEN_ENV_ROOT/roboeden-main"
python -m pip install -c roboeden/services/config/runtime-constraints.txt mcp
python -m pip check
```

<details>
<summary>Alternative profiles for offline learning and robot development</summary>

For offline learning with FR3, run the following from `roboeden-bootstrap`. To include the native toolchain for new robots, replace `main sam3d blender` with `all` in both commands.

```bash
python roboeden/tools/installation/install.py plan --profile main sam3d blender
python roboeden/tools/installation/install.py install --profile main sam3d blender
conda activate "$ROBOEDEN_ENV_ROOT/roboeden-main"
python -m pip check
```

The installer creates separate environments for reconstruction and Blender. See the [profile inventory](dependencies.md#profile-inventory) for each environment's contents.

</details>

Continue when `pip check` reports no broken requirements. In a new shell, use `source roboeden/tools/installation/activate.sh` from the repository root. If you chose a custom `ROBOEDEN_ENV_ROOT`, export that same absolute path first.

## 3. Prepare the weights

### SAM3 and GraspGenX

Prepare these files for both planning and offline learning. Download them after access is granted, or use the local option below. The preparation script checks the [recorded hashes](../runtime/resources/models/provenance.json) before linking the files.

```bash
huggingface-cli login
python - <<'PY'
import json, subprocess, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

p = json.loads(Path("runtime/resources/models/provenance.json").read_text())
sam = hf_hub_download("facebook/sam3", "sam3.pt")
grasp = snapshot_download(p["model_repo"], revision=p["model_revision"], allow_patterns=list(p["files"]))
subprocess.run([sys.executable, "roboeden/tools/installation/prepare_models.py",
                "--sam3", sam, "--graspgenx", grasp], check=True)
PY
```

<details>
<summary>Use existing files instead of downloading</summary>

Set `SAM3_CHECKPOINT` to the checkpoint file and `GRASPGENX_MODELS` to the directory containing `gen/` and `dis/`.

```bash
python roboeden/tools/installation/prepare_models.py --sam3 "${SAM3_CHECKPOINT:?}" \
  --graspgenx "${GRASPGENX_MODELS:?}"
```

</details>

### SAM3D and MoGe

<details>
<summary>Offline learning only</summary>

Use your authorized Hugging Face login to download the [pinned reconstruction models](../roboeden/services/config/reconstruction-models.json).

```bash
python roboeden/tools/installation/prepare_reconstruction_models.py --download
```

If you already have the files, use `python roboeden/tools/installation/prepare_reconstruction_models.py --sam3d "$SAM3D_MODELS" --moge "$MOGE_CHECKPOINT"` instead. Supply the directory containing `pipeline.yaml` and the MoGe checkpoint file.

</details>

## 4. Configure and verify

Choose **one** model backend. For a Codex account, replace `YOUR_MODEL` with a model available to your login.

```bash
codex login
roboeden configure --backend codex --model YOUR_MODEL
```

<details>
<summary>Alternative backend using a Responses API endpoint</summary>

Use an endpoint that supports images and tool calls. Replace the URL and model below. Export `MY_MODEL_KEY` securely in each shell before starting Studio or the CLI. Store only the variable name in the configuration.

```bash
roboeden configure --backend api \
  --api-base-url https://your-provider.example/v1 \
  --model YOUR_MODEL --key-env MY_MODEL_KEY --effort medium
```

</details>

Run both checks in `roboeden-main`. The first checks installed resources. The second exercises FR3 planning, simulation, perception and grasp generation on the GPU.

```bash
roboeden doctor
python roboeden/tools/installation/verify_installation.py --perception --output runs/install/planning-perception.json
```

Confirm that every doctor check shows `OK` and the report contains `"sam3_checked": true`. [Launch Studio or try a CLI task](../README.md#quickstart) to check your model connection. You can change the backend in **Studio → Settings**.

For offline learning, check the [stage services](release-validation.md#stage-services) and [reconstruction tools](release-validation.md#reconstruction-and-conversion) before starting a campaign. For robot development, follow [robot onboarding](../roboeden/services/skills/roboeden_add_robot/SKILL.md). See [troubleshooting](dependencies.md#troubleshooting) if a check fails.
