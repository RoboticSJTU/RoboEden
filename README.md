# RoboEden
**Learning reusable robot skills from scene observations through self-tasked practice.**
[Project website](https://roboticsjtu.github.io/RoboEden-website/)

This source release candidate runs in simulation. **RoboEden** practices offline
in a reconstructed scene and deploys a Skill & Experience Pack. **RoboEden-online**
starts without scene-specific offline practice and can author missing skills
in the current episode. Both plan from current public camera observations in the
original scene. Offline learning does not mean offline model inference.

| Original demo | CLI ID | Official deployment |
|---|---|---|
| Workstation Desk | ws001 | [Skill & Experience Pack](packs/ws001/manifest.json) |
| Cabinet & Drawers | cd001 | [Skill & Experience Pack](packs/cd001/manifest.json) |
| Cluttered Tabletop | ts001 | [Skill & Experience Pack](packs/ts001/manifest.json) |
| Kitchen Counter | dw001 | [Skill & Experience Pack](packs/dw001/manifest.json) |

## Start with planning
1. Use a Linux x86-64 GPU host with Vulkan, an NVIDIA driver, Conda, Python 3.11,
   bubblewrap and a complete Codex CLI. Follow the [installation skill](support/skills/roboeden_install/SKILL.md).
   From the checkout root, inspect the plan before installing:
   `python3.11 support/functions/install.py plan --profile planning`, then
   `python3.11 support/functions/install.py install --profile planning`. Activate the resulting
   main environment. Obtain and [verify the required weights](docs/installation.md#3-weights-licenses-pinned-versions-and-verification)
   separately. For full learning use profiles `main sam3d blender`; the optional
   `native` profile is for building new robot models, not ordinary FR3 deployment.
2. Use a **source checkout** with `python -m pip install --no-deps -e .` inside that
   environment. Editable installation matters: the CLI locates the adjacent scenes,
   packs and isolated launchers. Do not move only the Python wheel to another host.
3. Configure your backend once. The local Studio Settings dialog writes the same
   user profile as these commands:
   ```bash
   roboeden configure --backend codex --model gpt-6.2-astra
   # OR use a Responses-compatible image + tool-calling endpoint:
   # Supply MY_MODEL_KEY in your shell or secret manager before starting Studio.
   roboeden configure --backend api --api-base-url https://your-provider.example/v1 \
     --model YOUR_MODEL --key-env MY_MODEL_KEY --effort medium
   ```
   Native Codex uses the host login; an optional `--codex-base-url` is restricted to
   ChatGPT hosts to avoid sending a login token to a third party. Select API mode
   to use another base URL. API mode still uses the installed Codex agent runtime;
   it does **not** require a ChatGPT login. A chat-completions-only endpoint is
   insufficient. `roboeden configure` displays non-secret settings. The file is
   `roboeden/settings.json` under XDG_CONFIG_HOME (default: ~/.config).
   Jobs pin their effective settings. Do not place a token in a URL or pack.
4. Run `roboeden doctor` then `roboeden studio`. Open **http://127.0.0.1:8765/planning**.
   Select a scene, method and instruction. For a short test:
   ```bash
   roboeden plan --scene ws001 --task "Get a closer wrist view of the white mug without touching it." --seconds 60
   roboeden plan --scene ws001 --method online --task "Use observe_current once and name a visible object." --seconds 60
   ```
   No task starts on page load. STOP is not a scene reset. Reading a result,
   registering a tool, or a planner declaring completion is not a physical success verdict.

### Watch what the planner actually saw
The planning monitor follows the site's long-horizon demo layout: a large
simulator field camera on the left and the planner's camera inputs on the
right. Each timeline entry shows the dispatched tool, target, call status and
returned skill status when available. Normalized hint rectangles are drawn
only on their named **decision input** images, never on the post-action frame or
private field camera. Choose **Returned observations** to see new images delivered
by that tool. An observation-only action may legitimately have no box.
Selecting a past decision pins its planner evidence; the field camera remains
live (or shows the last frame after closeout). Open a saved job directly at
`/planning?run=RUN_ID`. This monitor is shared by official packs, user packs
and RoboEden-online.

## Learn from a scene
Use **http://127.0.0.1:8765/offline** or run:
```bash
roboeden learn --scene cd001 --id cabinet-learning --all
# Alternatively, run these phases in order with a single fresh ID:
roboeden learn --scene cd001 --id cabinet-staged --phase capture
roboeden learn --scene cd001 --id cabinet-staged --phase reconstruct
roboeden learn --scene cd001 --id cabinet-staged --phase tasks
roboeden learn --scene cd001 --id cabinet-staged --phase graph
roboeden learn --scene cd001 --id cabinet-staged --phase develop --seats 1
```
Production offline stages require a user service manager and stage-isolation
dependencies. Full learning is compute-intensive. Short smoke tests below do
**not** certify an unattended complete campaign.

| Stage | Handoff in Studio |
|---|---|
| 1 · Scene Observation | Committed, synchronized RGB-D recording, segments and video |
| 2 · Scene Reconstruction | Robot-base scene, asset catalog, model parameters and calibration-bound runtime config |
| 3A · Proposed Tasks | Scene-grounded initial language instructions |
| 3B · Merge & Minimize | Validated full graph, certified unit-edge directed Steiner tree, goal witnesses and editable projected development routes |
| 3C · Practice & Verify | Supervisor batches, acknowledged active actions/edges, attempts, L5 verification, publication and final pack |

An implication edge requires no physical action. It still counts as one edge
in the graph objective. The compiler verifies the projected route reaches the
original goal. Graph feasibility is not robot verification. The supervisor's
live graph distinguishes single-edge work from independent full-task replay.
Already-satisfied or covered routes are not new task successes.

Stages persist evidence under the ignored runs directory. A repeated call to
a completed stage checks its pinned handoff rather than replaying it. After
an interrupted physical stage, inspect its evidence and resolve the pending
owner before a new attempt. There is no general-purpose unsafe reset/retry button.
If an articulation request needs clarification the capture coordinator can wait;
use the [demonstrator guide](simulation_human/skills/scene_demo_agent/SKILL.md).

## Deploy your learned pack
A pack directory contains `manifest.json` (format, method, robot, scenes, upstream
revision and SHA-256) and `product/` (policies, tool registry, experience,
planner and configuration). The four official packs are separate from
[packs/online-starter](packs/online-starter/manifest.json). The latter includes
basic tool usage guidance, not the four scene-specific libraries.

On verified development closeout the coordinator exports
`runs/studio/<id>/pack/`. Select that folder under **Pack source** in the same
planning page, or call:
```bash
roboeden plan --scene cd001 --pack runs/studio/cabinet-staged/pack --task "Open the lower drawer."
```
Only load code packs you trust. The host validates compatibility and hashes, then
uses a run-local snapshot for the planner and robot skills. The old internal
directory name is an implementation detail, not the public distribution format.
Online-authored revisions stay in the episode. Neither the private evaluation camera
nor the source world's object poses are planner input.

## Extend and verify
- [Add a robot](support/skills/roboeden_add_robot/SKILL.md): calibration, joint and gripper mappings, collision models and native integration. No hardware certification.
- [Add a simulation (experimental / incomplete)](support/skills/roboeden_add_simulation/SKILL.md):
  a real SAPIEN table/block contract smoke; a different physics engine still
  needs an adapter and its own validation.
- [Validation and limitations](docs/release-validation.md) · [Notices and publication gates](NOTICES.md).
