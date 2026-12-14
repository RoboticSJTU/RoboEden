# RoboEden

**Learning Reusable Robot Skills from Scene Observations through Self-Tasked Practice**

[Project Website](https://www.ropl.ai/RoboEden/) &nbsp;&middot;&nbsp;
[Paper (arXiv)](https://arxiv.org/pdf/2612.08837) &nbsp;&middot;&nbsp;
[Architecture](docs/architecture.md) &nbsp;&middot;&nbsp;
[Installation](docs/installation.md) &nbsp;&middot;&nbsp;
[Notices](NOTICES.md)

---

**RoboEden** observes a target scene once through passive RGB-D cameras, reconstructs a manipulable digital twin, proposes and minimizes a task graph, and practices skills offline in simulation to build a reusable **Skill & Experience Pack**. At deployment time, the robot plans zero-shot from live public camera observations in the original scene.

This open-source repository provides a unified CLI and local **RoboEden Studio** web console supporting both methods in simulation:

- **RoboEden** (`--method learned`): Deploys a scene-specific **Skill & Experience Pack** learned offline in the reconstructed digital twin.
- **RoboEden-online** (`--method online`): Starts from the [online starter pack](packs/online-starter/manifest.json) without scene-specific offline practice and authors missing skills on the fly during the current episode.

> *Note:* "Offline learning" refers to practicing in a reconstructed digital twin prior to test-time deployment—not network-free model inference.

---

## Benchmark Scenes & Official Packs

| Scene | CLI ID | Official Pack |
| :--- | :---: | :--- |
| **Workstation Desk** | `ws001` | [`packs/ws001/manifest.json`](packs/ws001/manifest.json) |
| **Cabinet & Drawers** | `cd001` | [`packs/cd001/manifest.json`](packs/cd001/manifest.json) |
| **Cluttered Tabletop** | `ts001` | [`packs/ts001/manifest.json`](packs/ts001/manifest.json) |
| **Kitchen Counter** | `dw001` | [`packs/dw001/manifest.json`](packs/dw001/manifest.json) |

---

## Quickstart

### 1. Environment & Model Weights
Requires a **Linux x86-64 GPU host** with Vulkan, NVIDIA driver, Conda, Python 3.11, `bubblewrap`, and the Codex CLI. Follow the [installation skill](support/skills/roboeden_install/SKILL.md) or [installation guide](docs/installation.md):

```bash
# Clone the repository
git clone https://github.com/RoboticSJTU/RoboEden.git
cd RoboEden

# Inspect and install the planning environment
python3.11 support/functions/install.py plan --profile planning
python3.11 support/functions/install.py install --profile planning

# Activate the main Conda environment, then install RoboEden in editable mode
python -m pip install --no-deps -e .
```

- **Editable source checkout required:** The CLI resolves adjacent scenes, packs, and isolated stage launchers relative to the repository root; do not relocate only the Python wheel.
- **Weights:** Download and verify required model weights separately—see [Weights & Verification](docs/installation.md#3-weights-licenses-pinned-versions-and-verification).
- **Full offline learning:** Also install profiles `main`, `sam3d`, and `blender` (the optional `native` profile is only needed when compiling new robot models).

### 2. Configure Inference Backend
Configure your model backend once (saved to `${XDG_CONFIG_HOME:-~/.config}/roboeden/settings.json`; also editable in **RoboEden Studio → Settings**):

```bash
# Option A: Local Codex CLI (uses existing host login)
roboeden configure --backend codex --model gpt-6.2-astra

# Option B: Custom Responses-compatible endpoint (image + tool calling required)
# Export MY_MODEL_KEY in your shell before launching Studio or CLI jobs.
roboeden configure --backend api \
  --api-base-url https://your-provider.example/v1 \
  --model YOUR_MODEL \
  --key-env MY_MODEL_KEY \
  --effort medium
```

> API mode uses the installed Codex agent runtime without requiring a ChatGPT login; chat-completions-only endpoints are not supported. Never place tokens in URLs or packs.

### 3. Verify & Launch RoboEden Studio

```bash
roboeden doctor
roboeden studio
```

Open **`http://127.0.0.1:8765/planning`** for online planning or **`http://127.0.0.1:8765/offline`** for the offline learning pipeline.

Or run a quick planning smoke test from the CLI:

```bash
# RoboEden (official learned pack)
roboeden plan --scene ws001 \
  --task "Get a closer wrist view of the white mug without touching it." \
  --seconds 60

# RoboEden-online (no offline scene pack)
roboeden plan --scene ws001 --method online \
  --task "Use observe_current once and name a visible object." \
  --seconds 60
```

---

## RoboEden Studio

**RoboEden Studio** (`http://127.0.0.1:8765/`) is a loopback-only control plane backed by the same Python job coordinators as the CLI:

- **Online Planning (`/planning`):** Select a scene, method (`RoboEden` or `RoboEden-online`), pack source, and task instruction. The execution monitor pairs the live simulator field camera (left, operator-only) with the planner's camera inputs (right) and an interactive action timeline. Normalized hint boxes are drawn strictly on their named **decision input** frames; switch to **Returned observations** to inspect post-action frames. Inspect any saved run directly at `/planning?run=RUN_ID`.
- **Offline Learning (`/offline`):** Run the full capture-to-pack pipeline or step through individual stages while inspecting verified handoffs, the minimized directed task graph, developing edges, and published artifacts.
- **Safety semantics:** Opening Studio never starts a robot; requesting stop halts at the next supported boundary (not a scene reset); a completed tool call or planner stop is not itself a physical success verdict.

---

## Offline Learning Pipeline

Run all stages end-to-end or step through them with a single fresh run ID:

```bash
# Full pipeline
roboeden learn --scene cd001 --id cabinet-learning --all

# Staged execution
roboeden learn --scene cd001 --id cabinet-staged --phase capture
roboeden learn --scene cd001 --id cabinet-staged --phase reconstruct
roboeden learn --scene cd001 --id cabinet-staged --phase tasks
roboeden learn --scene cd001 --id cabinet-staged --phase graph
roboeden learn --scene cd001 --id cabinet-staged --phase develop --seats 1
```

| Stage | Phase Flag | Verified Handoff |
| :--- | :---: | :--- |
| **1 · Scene Observation** | `capture` | Synchronized RGB-D recording, segments, and observation video |
| **2 · Scene Reconstruction** | `reconstruct` | Robot-base scene, asset catalog, model parameters, and calibration-bound config |
| **3A · Proposed Tasks** | `tasks` | Scene-grounded language instructions |
| **3B · Merge & Minimize** | `graph` | Validated full graph, certified directed Steiner tree, goal witnesses, and routes |
| **3C · Practice & Verify** | `develop` | Parallel skill development, full-task verification, and exported Skill & Experience Pack |

### Deploying Your Learned Pack
After verified closeout, the coordinator exports `runs/studio/<id>/pack/` containing `manifest.json` (format, robot/scene compatibility, upstream revision, SHA-256) and `product/` (skill policies, tool registry, experience library, planner, and config). Load it via **Pack source** in Studio or the CLI:

```bash
roboeden plan --scene cd001 \
  --pack runs/studio/cabinet-staged/pack \
  --task "Open the lower drawer."
```

Only load code packs you trust. The host validates compatibility and digests, then snapshots the pack into an immutable run-local copy.

---

## Repository Structure

```text
RoboEden-open-source/
├── roboeden/            # Public CLI (`roboeden`), Studio server, graph minimizer, and job coordinators
├── studio/              # Loopback Studio web UI (Online Planning & Offline Learning console)
├── packs/               # Four official Skill & Experience Packs (`ws001`, `cd001`, `ts001`, `dw001`) + `online-starter`
├── libraries/           # Core packages: runtime, robot, grasping, pointcloud, sapien, simulator_bridge, inference_runtime
├── simulation_human/    # Original simulation scenes, demo host, and capture bridge
├── stages/              # Isolated stage workers (capture, reconstruction, task development, evaluation)
├── resources/           # Robot URDFs/calibrations (`fr3_real`), scene metadata, and model provenance
├── support/             # Installation scripts, agent skills (`install`, `add_robot`, `add_simulation`), task-design & stage-3 tooling
├── docs/                # Architecture, installation, dependencies, robot selection, and release validation
└── tests/               # Unit tests, release checks, and Studio browser smoke test
```

---

## Documentation & Extensions

- **Architecture & Runtime Boundaries:** [`docs/architecture.md`](docs/architecture.md)
- **Installation & Weights:** [`docs/installation.md`](docs/installation.md) · [`docs/dependencies.md`](docs/dependencies.md)
- **Robot Selection & Adding a Robot:** [`docs/robot-selection.md`](docs/robot-selection.md) · [`support/skills/roboeden_add_robot/SKILL.md`](support/skills/roboeden_add_robot/SKILL.md)
- **Adding a Simulation (Experimental):** [`support/skills/roboeden_add_simulation/SKILL.md`](support/skills/roboeden_add_simulation/SKILL.md)
- **Demonstrator Guide (Capture Clarification):** [`simulation_human/skills/scene_demo_agent/SKILL.md`](simulation_human/skills/scene_demo_agent/SKILL.md)
- **Validation Scope & Notices:** [`docs/release-validation.md`](docs/release-validation.md) · [`NOTICES.md`](NOTICES.md)

---

## Acknowledgments

We thank the teams behind the following projects:

- **Scene reconstruction:** We use [SAM 3](https://github.com/facebookresearch/sam3) to segment objects, [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) to reconstruct individual object models, and [CuACD](https://github.com/eliphatfs/cuacd) to generate collision geometry.
- **Grasping and motion planning:** [GraspGenX](https://github.com/NVlabs/GraspGenX) proposes grasps when geometric methods find no valid candidates. [VAMP](https://github.com/KavrakiLab/vamp) provides collision checking and motion planning.
- **Robot model preparation:** We use [Foam](https://github.com/CoMMALab/foam) and [Cricket](https://github.com/CoMMALab/cricket) to prepare robot collision models offline.

## Citation

If you find RoboEden useful in your research, please cite:

```bibtex
@misc{tang2026roboedenlearningreusablerobot,
  title         = {RoboEden: Learning Reusable Robot Skills from Scene Observations through Self-Tasked Practice},
  author        = {Wenjing Tang and Jintian Cai and Yuan Liu and Jingwen Shang and Siwei Chen and Cewu Lu and Panpan Cai},
  year          = {2026},
  eprint        = {2612.08837},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.08837}
}
```
