# RoboEden public release proposal
Approved design record. See README.md for implemented commands, on-disk layout and validation scope.

## Public contract
One repository, one local console and CLI, two methods. RoboEden learns before deployment; RoboEden-online authors skills during the current episode without scene-specific offline practice. "Offline" does not mean network-free inference. Original simulations are sources of observations during capture and deployment targets during planning. Offline practice uses the reconstructed twin, not the source world. A passive scene or articulation observation is not a demonstration of a target task.

Use the [project website](https://roboticsjtu.github.io/RoboEden-website/) for display names, visual language and method order; use the manuscript *RoboEden: Learning Reusable Robot Skills from Scene Observations through Self-Tasked Practice*, Sections III–IV, for method semantics. Do not present paper scores as new release test results.

| Display name | ID | Source scene in the research tree (original configuration only) |
|---|---|---|
| Workstation Desk | ws001 | complex_workstation_v1 |
| Cabinet & Drawers | cd001 | cd001 |
| Cluttered Tabletop | ts001 | toy_sorting_v1 |
| Kitchen Counter | dw001 | countertop_dishwasher_v1 |

Proposed target layout (relative to the public repository root):

    src/roboeden/           CLI, provider settings, job and artifact manifests
    workflows/offline/     capture, reconstruct, practice (propose, graph, develop)
    workflows/planning/    explicit host snapshot; learned and online-only modes
    libraries/             robot, perception, motion, inference, simulation contracts
    demos/                 four original scene manifests and shared permitted assets
    robots/                versioned robot resources and deployment bindings
    packs/                 four official learned packs and a separate online starter
    studio/                loopback server, UI, local static assets
    skills/                install, add robot, add simulation (experimental)
    docs/                  quick starts, contracts, troubleshooting, attribution
    tests/                 portable fixtures, release checks, bounded simulator smokes

## Source map and migration gates
Paths in this section refer to the research repository root. Do not copy its Git history or use it at runtime.

1. Inventory and pin a file allowlist, including reviewed working-tree changes, symlinks and transitive dependencies of scene builders, URDFs, textures, robot tools, prompts and workers. Preserve upstream notices. Record original and packaged hashes separately; resolve publication rights for code, meshes, robot models, weights and sample media independently. Fetch restricted resources only from authorized upstreams with version/checksum and user instructions; block an affected demo if that route cannot reproduce it. Exclude runs, local deployment records, credentials, transcripts, paper drafts, backups, research baselines, benchmark pools and unrelated vendor trees. Do not change or clean the research workspace.
2. Wrap support/skills/roboeden_install and support/installation as plan/install/doctor, separating planning-only dependencies from reconstruction and offline development. Preflight Python, SAPIEN/Vulkan/GPU, native planners, local perception weights and required stage isolation; check Blender, SAM3D and CuACD for full learning. Do not reinstall unrelated shared tools. Start with the supplied FR3. Resolve package and scene assets without absolute host paths or a second checkout.
3. Define a versioned **Skill & Experience Pack** containing the Skill Library, Experience Library, planner and configuration, tool/runtime requirements, scene/robot compatibility, provenance, digest and invocation example. Import four official packs from releases/stage4_inputs/<scene>/agent_generated, not the development seed. For user packs export the selected verified run-local release, not a live campaign directory. Introduce the public name at the loader/manifest boundary before changing any internal Python import or tool ID. Preserve the read-only development seed, isolated working copies, controller feedback and automatic-return trigger/config.
4. Bring up original-world planning first. Use stages/evaluation host/snapshot behavior, the four original bindings from its dashboard catalog, and the separate online runtime in releases/online/efficient-v4/product. Supply a public launcher without depending on the local-only baseline launcher. Official and user packs use the same loader; online-only uses starter tools, no offline experience, with session-local authoring and no cross-episode writes. Keep source snapshots immutable and private scene/diagnostic interfaces out of the planner.
5. Wire capture and reconstruction from stages/capture and stages/reconstruction into the support/task_design and support/stage3 development workflow. A host coordinator owns the demo endpoint, isolated workers, readiness, handoffs, stop/resume and teardown; do not concatenate shell commands and hope the previous stage finished. Make the same stage commands available standalone and under one run-all action. Refuse stale, missing or incompatible artifacts. Persist run ID, versions, upstream digests, receipts and error reason at each completed boundary. Resume at a verified boundary, not by blindly rerunning a physical action.
6. Build the Studio on the same CLI/job service, reusing the supervisor event/projection contracts and evaluation monitor where applicable. No second scheduler. Keep the read-only evidence feed separate from explicit job controls. Close the release with robot/simulator guides and bounded tests.

## Global inference configuration
One user-level settings file under the XDG config directory, shared by CLI, Studio, child agents, planner and recovery/review workers. Choose native Codex CLI using the host's existing login, or a custom API profile with base URL, model, credential reference, protocol and optional role overrides. Deploy an adapter per calling path rather than only overriding the final planner: task design already has a distinct provider path and the existing evaluation Responses variant is opt-in. Prefer Responses-compatible endpoints for tool-using coding agents; do not promise arbitrary chat-only endpoints work. Validate image input, required tool calls and provider-specific stage requirements before launch; fail explicitly with no silent fallback. CLI override > selected saved profile > documented defaults. Keep only redacted effective settings and a profile fingerprint with a run. Never embed keys in packs, browser storage, logs, argv or prompts; brokers supply scoped access where needed. Do not expose host credentials to generated skill code. Changing a global default affects new runs, not a live run silently.

## Studio interaction and evidence
Serve two local pages with a common scene selector and settings panel. White canvas, editorial serif headlines, sans-serif controls, teal accent (#0f766e), fine rules; bundle permitted assets or use system fonts, no runtime CDN dependency.

| Page / action | Output or evidence |
|---|---|
| Offline 1: Scene Observation | Synchronized RGB-D recording, view/time index, sample frames and handoff status |
| Offline 2: Scene Reconstruction | Reconstructed assets, articulation/collision previews, base-frame bundle and validation |
| Offline 3A: Proposed Tasks | Fresh scene-grounded tasks; optional labeled official input; report already-satisfied goals separately |
| Offline 3B: Merge and Minimize | Validated sequences, full and minimized graph, before/after counts, solver status, goal witnesses and selected routes |
| Offline 3C: Closed-Loop Skill Learning | Scheduler batches and active seats; current named action/edge, trial receipts, evidence, independent full-task verification, published pack |
| Online Planning | Select official pack, local pack or RoboEden-online; enter instruction; show observations, selected/authored skill, action receipt, elapsed time, final state and supported result |

Graph minimization is a release gate: the paper minimizes directed edges preserving all goals from the common start, with implication transitions distinct from actions. The existing graph/path_cover MILP minimizes the number of selected paths to cover action groups. Do not relabel the latter or the website animation as the former. Trace and verify the actual minimizer or implement the stated formulation; verify an optimum on a tiny known graph and preserve goal witnesses. Scheduling and physical acceptance are separate checks.

Display developing edges only after acknowledged action_started, keyed by graph revision, assignment, action name and repeated occurrence. Distinguish attempt, retry/block, independent full-chain verification (L5) and publication. No event means unknown. Stale graphs or heartbeats do not certify progress. Show last evidence and wait separately. Do not send the operator's graph or privileged evaluation camera to the acting agent.

Proposed CLI examples: `roboeden configure`; `roboeden studio`; `roboeden learn --scene ws001 --all`; `roboeden plan --scene ws001 --pack official:ws001 --task "..."`; substitute a local pack for the same command or use `--method online` without a learned pack. Document how to inspect, export, load and verify a pack.

## Extensions and acceptance
Convert support/skills/roboeden_add_robot into a public checklist: provenance, URDF and joint mapping, camera and gripper frames, sphere models, native planner registration, IK/collision, RGB-D and one bounded movement. A simulator check is not hardware certification.
Add an explicitly **experimental / incomplete** add-simulation skill. Distinguish a new scene using the existing SAPIEN bridge from a new SimulatorBackend. Exercise reset, get_observation, robot_info, step and close with a table, block and camera. Check RGB-D format, metric depth, joints, gripper normalization, timestamps, observed motion, deterministic reset and release. A SAPIEN scene fixture alone does not certify another simulator.

After approval, time-box all smokes. Start from a standalone install outside the research checkout. For all four original scenes, resolve transitive assets and observe a real initial RGB-D frame. For each scene and each method start the selected host/planner, bound the action/time budget, capture one observable feedback cycle and stop; include a local-pack round trip. Verify the three offline handoffs with small fixtures, graph reachability and the known optimum, and at least one bounded real robot-in-simulation action. Exercise live Studio state, stale/repeated events, interruption/reload and both provider paths (mock protocol + bounded real probe when credentials permit). Label fixture, replay, live smoke, unavailable and not run distinctly. Do not run full reconstruction campaigns, full Stage 3 learning, or long-horizon benchmarks for packaging acceptance.

Review-stage static check: all eight pinned Imagine/Sequence files match the official baseline manifest. Counts are 77 proposed tasks, 76 eligible; this is not physical verification. All four original scene entry/configuration/camera/joint selections and released pack planner/experience/server entry files resolve in the research checkout. TS001 has no scene-local demo.json: the demo binding must allow observation without a scripted articulation preset. Remaining gates include clean-install closure, license disposition, graph minimizer equivalence and global provider coverage. No release implementation or runtime result is claimed here.
