# RoboEden

**Learning Reusable Robot Skills from Scene Observations through Self-Tasked Practice**

[Project Website](https://www.ropl.ai/RoboEden/) &nbsp;&middot;&nbsp;
[Paper (arXiv)](https://arxiv.org/pdf/2612.08837) &nbsp;&middot;&nbsp;
[Reproduction](roboeden/evaluation/README.md) &nbsp;&middot;&nbsp;
[Architecture](docs/architecture.md) &nbsp;&middot;&nbsp;
[Installation](docs/installation.md) &nbsp;&middot;&nbsp;
[Citation](#citation)

---

**RoboEden** observes a target scene once through passive RGB-D cameras, reconstructs a manipulable digital twin, proposes and minimizes a task graph, and practices skills offline in simulation to build a reusable **Skill & Experience Pack**. At deployment time, the robot plans zero-shot from live public camera observations in the original scene.

This release provides four simulated scenes, 20 task instructions, four learned packs and one online starter. Run either method through the CLI or **RoboEden Studio**.

- **RoboEden** (`--method learned`): Deploys a scene-specific **Skill & Experience Pack** learned offline in the reconstructed digital twin.
- **RoboEden-online** (`--method online`): Starts from the [online starter pack](runtime/packs/online-starter/manifest.json) without scene-specific offline practice and authors missing skills on the fly during the current episode.

> Offline learning takes place in the digital replica before deployment. Model inference can still require network access.

---

## RoboEden V2 · Coming soon

RoboEden V2’s enhanced skill-learning framework will enable robots to perform more complex tasks over longer horizons.

| Drawing with a mouse | Drawing on a whiteboard | Maze navigation |
| :---: | :---: | :---: |
| ![The robot moves a wireless mouse to paint a sun, a house and a tree on screen.](docs/media/mouse-paint.gif) | ![The robot switches markers to draw the same scene on a whiteboard.](docs/media/whiteboard.gif) | ![The robot presses down on a toy bus and steers it through a maze to the checkered finish.](docs/media/maze-a.gif) |

---

## Framework

| Stage | Role in RoboEden | Paper |
|---|---|---|
| [01 · Observe & Replicate](roboeden/stages/scene_replication/README.md) | Record a scene and reconstruct an interactive digital replica. | III-A.1 |
| [02 · Task Imagination](roboeden/stages/task_imagination/README.md) | Propose tasks, minimize a shared task graph and schedule practice. | III-A.2–3 |
| [03 · Skill Learning](roboeden/stages/skill_learning/README.md) | Develop, verify and consolidate skills and experience through closed-loop practice. | III-B |
| [04 · Deployment](roboeden/stages/deployment/README.md) | Plan and execute unseen requests with current observations and action feedback. | III-C |

The [architecture guide](docs/architecture.md) maps the paper to the implementation.
[Evaluation](roboeden/evaluation/README.md) covers the released simulation subset and its
differences from the paper protocol.

---

## Scenes and tasks

| Scene | CLI ID | Tasks | Official pack |
| :--- | :---: | :--- | :--- |
| **Workstation Desk** | `ws001` | [5 instructions](roboeden/simulation/scenes/ws001/test_tasks.txt) | [`runtime/packs/ws001/manifest.json`](runtime/packs/ws001/manifest.json) |
| **Cabinet & Drawers** | `cd001` | [5 instructions](roboeden/simulation/scenes/cd001/test_tasks.txt) | [`runtime/packs/cd001/manifest.json`](runtime/packs/cd001/manifest.json) |
| **Cluttered Tabletop** | `ts001` | [5 instructions](roboeden/simulation/scenes/ts001/test_tasks.txt) | [`runtime/packs/ts001/manifest.json`](runtime/packs/ts001/manifest.json) |
| **Kitchen Counter** | `dw001` | [5 instructions](roboeden/simulation/scenes/dw001/test_tasks.txt) | [`runtime/packs/dw001/manifest.json`](runtime/packs/dw001/manifest.json) |

---

## Quickstart

To try a published pack, use the **planning** profile on a Linux x86-64 host with an NVIDIA GPU. For a CPU-only check, follow [these tests](docs/release-validation.md#cpu-checks) instead.

```bash
git clone https://github.com/RoboticSJTU/RoboEden.git
cd RoboEden
```

Follow the [installation guide](docs/installation.md) to install the environment, verify the weights and configure a model. Keep the `roboeden-main` environment active.

**Studio.** Start the local server and open [Online Planning](http://127.0.0.1:8765/planning). Choose **Workstation Desk**, select **RoboEden**, and enter a task.

```bash
roboeden studio
```

**CLI.** To try the same scene from a terminal, run one bounded request. This uses your configured model and may incur inference costs.

```bash
roboeden plan --scene ws001 --seconds 60 \
  --task "Get a closer wrist view of the white mug without touching it."
```

Use `--method online` to start with the online starter. See [Deployment](roboeden/stages/deployment/README.md) for both methods and how to load your own pack.

## RoboEden Studio

Studio runs on the local machine and shares the CLI job coordinators.

- **[Online Planning](http://127.0.0.1:8765/planning)** shows the operator camera on the left and planner inputs on the right. Hint boxes appear on the corresponding decision frames. Select **Returned observations** to inspect the result of an action, or reopen a saved run at `/planning?run=RUN_ID`.
- **[Offline Learning](http://127.0.0.1:8765/offline)** shows the verified handoffs, task graph, practice progress and exported pack.

Opening Studio starts no robot. Stop takes effect at the next supported boundary and leaves the scene in place. Verify the physical outcome from observations.

<a id="learn-from-a-scene"></a>

## Offline Learning Pipeline

To build a new pack, install the [offline learning profile](docs/installation.md#2-install-the-software) and [reconstruction models](docs/installation.md#sam3d-and-moge). Use a fresh ID for each learning run.

```bash
roboeden learn --scene cd001 --id cabinet-learning --all
```

The coordinator verifies each handoff before continuing. You can also [run the five phases separately](docs/architecture.md#run-offline-learning-in-phases). After verification, [deploy the exported pack](roboeden/stages/deployment/README.md#deploy-a-local-pack) from `runs/studio/cabinet-learning/pack/`.

---

## Repository Structure

```text
RoboEden/
├── roboeden/    # CLI, four research stages, simulation, evaluation and Studio
├── runtime/     # Shared libraries, FR3 resources, packs and third-party code
└── docs/        # Installation, architecture and release validation
```

---

## Documentation & Extensions

- **Architecture & Runtime Boundaries:** [`docs/architecture.md`](docs/architecture.md)
- **Installation & Weights:** [`docs/installation.md`](docs/installation.md) · [`docs/dependencies.md`](docs/dependencies.md)
- **Robot Selection & Adding a Robot:** [`docs/robot-selection.md`](docs/robot-selection.md) · [`roboeden/services/skills/roboeden_add_robot/SKILL.md`](roboeden/services/skills/roboeden_add_robot/SKILL.md)
- **Adding a Simulation (Experimental):** [`roboeden/services/skills/roboeden_add_simulation/SKILL.md`](roboeden/services/skills/roboeden_add_simulation/SKILL.md)
- **Demonstrator Guide (Capture Clarification):** [`roboeden/simulation/skills/scene_demo_agent/SKILL.md`](roboeden/simulation/skills/scene_demo_agent/SKILL.md)
- **Validation Scope & Notices:** [`docs/release-validation.md`](docs/release-validation.md) · [License](LICENSE) · [Third-party notices](docs/references/NOTICES.md)

---

## Acknowledgments

We thank the teams behind the following projects.

- **Scene reconstruction:** We use [SAM 3](https://github.com/facebookresearch/sam3) to segment objects, [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) to reconstruct individual object models, and [CuACD](https://github.com/eliphatfs/cuacd) to generate collision geometry.
- **Grasping and motion planning:** [GraspGenX](https://github.com/NVlabs/GraspGenX) provides grasp proposals. [VAMP](https://github.com/KavrakiLab/vamp) provides collision checking and motion planning. [Warp](https://github.com/NVIDIA/warp) supports GPU point-to-sphere queries.
- **Robot model preparation:** We use [Foam](https://github.com/CoMMALab/foam) and [Cricket](https://github.com/CoMMALab/cricket) to prepare robot collision models offline.

## Citation

Please cite the paper and record the Git revision for your experiment. [CITATION.cff](CITATION.cff) contains the software metadata.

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
