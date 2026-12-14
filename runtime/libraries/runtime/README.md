# Runtime

`roboeden_runtime` provides runtime support shared by skills, hosts, and task runners; it does not plan or select actions.

| Module | Purpose |
|---|---|
| `hosting.host` | Start the scene, robot session, inference services, and recording; publish host information |
| `hosting.checkpoint` | Development-side simulation-state save, list, and restore operations, separate from product actions |
| `hosting.scene` | Load robot_base scene assets, initial joint states, and physics parameters |
| `hosting.launch`, `hosting.isolation` | Connect to the host and configure skill resource mounts and shared inference services |
| `hosting.session` | Private connection information and host/client occupancy locks |
| `configuration` | Robot, camera, and model resource configuration |
| `robot_session` | Backend-neutral full-trajectory execution, final-step observation caching, and explicit application-capability callbacks |
| `capture_transport` | Capture-specific data protocol: per-frame synchronous feedback and final receipts, with no raw step/reset/furniture interfaces |
| `bridge`, `wire`, `observation` | Local sockets, public RGB-D encoding/decoding, and session proxies |
| `action_log` | Host-controlled action history and per-call logs |
| `process`, `isolation` | Host lifecycle, output locks, and Linux isolation commands |
| `cache`, `timing` | Optional perception caching and nested-stage timing |
| `_io` | Internal JSON persistence |

Requires Python 3.11+; process locks and isolation target Linux. See [full installation](../../../docs/installation.md) and the [API](docs/api.md).

## Starting the host

Inside the isolated [Stage 3 launch](../../../README.md#learn-from-a-scene), the current directory is the campaign root. When the launcher receives one scene bundle and an explicit deployment, it binds the local config once and exports `ROBOEDEN_RUN_CONFIG` and `ROBOEDEN_SCENE_BUNDLE`. With those set, start the host directly:

```bash
python -B -m roboeden_runtime.hosting.host \
  --agent-config "$ROBOEDEN_RUN_CONFIG" --scene-package "$ROBOEDEN_SCENE_BUNDLE" \
  --output host --session-file session.json >host-start.log 2>&1
```

The host creates `host/` itself. Read `host/host.json` for the startup phase and wait for `status: ready` before calling robot tools. Reuse a ready host on resumption; do not rerun setup or reset the scene. If the launcher did not bind the scene, supply the selected bundle and bind it explicitly:

```bash
python -B -m roboeden_runtime.agent_workspace \
  --workspace "$ROBOEDEN_AGENT_GENERATED" --deployment "$ROBOEDEN_AGENT_CONFIG" \
  --scene-package "$SCENE_BUNDLE" --output agent_config.toml
python -B -m roboeden_runtime.hosting.host \
  --agent-config agent_config.toml --scene-package "$SCENE_BUNDLE" \
  --output host --session-file session.json
```

Set `SCENE_BUNDLE` to the supplied reconstruction bundle's path in the sandbox. If resuming an existing campaign, verify and reuse its local configuration. The Stage 3 host and worker reject application paths outside the run’s workspace. For Stage 4, use the [trusted evaluation host](../../../roboeden/evaluation/README.md) with an explicit product source instead.

Host outputs include `host.json`, `lifecycle.json`, `inference.json`, and initial/final RGB images and execution video under `evidence/`; action records go to `control/logs/`, or a directory specified with `--log-dir`.

### Immediate action-video review

Each robot trajectory produces finalized multi-camera MP4 clips before its execution receipt returns, while the host remains running. Clips include the initial frame and every observed control step, from robot cameras and the host evaluation camera. Find them through `control/logs/<action-id>/result.json` → `executions[].recording.manifest`; paths are relative to the host output directory. Each `evidence/trajectories/<recording-id>/manifest.json` maps camera names to sibling videos and records frame step/time, execution outcome, and recording errors. Custom `--log-dir` changes the log location, not the recording-path base.

Primary manipulation and automatic return are separate trajectories: review their clips in `executions` order. Interrupted trajectories also close their available clips. Recording errors do not change the robot execution result. These are development-side RGB videos, not new planner observations or dense RGB-D recordings. Actions that submit no robot trajectory have no trajectory clip; simulated assistance remains separately labeled evidence.

The simulation host uses RGB-only intermediate recording steps: every control step still advances the same physics and supplies all camera RGB frames, at unchanged resolution and frame rate. Depth readback, depth conversion, and full observation copying occur at the trajectory boundary, including interruption. Final RGB-D comes from that last rendered state without an extra simulation step or render. The public observation schema, camera calibration, video encoders, and immediate-playback behavior are unchanged. Scene observation dense RGB-D capture and ordinary bridge `step()` retain their existing full-observation path. Backends without the optional recording-step capability use that path too.

The existing whole-session `evidence/recording.mp4` remains for final reports and may not be playable until host shutdown. Use the trajectory clips during development rather than stopping the host to finalize that file. Already-running hosts need a coordinated state-preserving restart to load this update; it cannot recover unrecorded past camera views. See [checkpoint restoration](docs/checkpoints.md).

Outside a scoped launch, the runtime host retains its [seed configuration](../../../roboeden/stages/skill_learning/seed/config.toml) for standalone checks. It is not a Stage 3/4 campaign launcher. `simulation.scene_package` resolves relative to the runtime config. Scoped Stage 3 launch sets `ROBOEDEN_SKILLS_SESSION_FILE` to the campaign's `session.json`; an explicit `--session-file` overrides it. Outside a scoped launch, without either setting the host and launcher use `$XDG_STATE_HOME/roboeden/skills-session.json`, or `~/.local/state/roboeden/skills-session.json` when that environment variable is unset.

Use a new output directory for every run. The host's `host.json` contains the session location, initial images, and public camera list; connect clients after `Ready` appears. Public observations contain only cameras from the robot configuration; `evaluation` is exclusively for host recording and development evidence and never enters skill caches or planner inputs.

## MCP process

Start the skill client through stdio:

```bash
python -I -B -m roboeden_runtime.hosting.launch --session-file runs/task_development/pb001/session.json
```

The launcher reads the host session, configures public resources and writable log directories, and starts `action_skills.server`. Each host connects to only one skill client; clients do not directly load scenes or create native bridges.

[Codex tool calls](../../../roboeden/stages/skill_learning/seed/library_mcp/README.md), [script clients](../../../roboeden/stages/skill_learning/seed/examples/grasp_and_place/README.md), and the [task planner](../../../roboeden/stages/skill_learning/seed/task_planner/README.md) use the same execution chain. Client exit does not require host shutdown. During Stage 3, retain the host between actions, clients and intermediate deliveries under the [Lead campaign lifecycle](../../../roboeden/stages/skill_learning/agents/roles/lead.md#campaign-lifecycle). When an actual stop, necessary recovery or coordinated resource release is authorized, first end active clients, then press Ctrl+C in the host terminal or use the same session file:

```bash
python -B -m roboeden_runtime.hosting.host --stop --session-file runs/task_development/pb001/session.json
```

## Development-state rollback

The host automatically saves `C0` at startup. After ending the skill client, use `hosting.checkpoint save/list/restore` to manage predecessor final states, and reconnect the client after restoration; checkpoints are not exposed to the product planner. Strictly matched cross-process restoration is supported; see [save and restore](docs/checkpoints.md).

Application entry points/source_roots/assistance_factory come from the deployment configuration's `[application]` section; the shared core does not import action_skills. The Stage 3 seed does not register simulated assistance. Other products may supply their own optional factory; capture does not load it.

## Robot selection

Use the project [robot selector](../../../docs/robot-selection.md). Maintained stage templates reference it instead of repeating robot identity or resource roots. Generated deliveries pin their own robot-profile snapshot; existing evidence is not rewritten when the project selection changes.

### Inference hosting

The host starts grasp inference and exposes grasp generation and gripper geometry through a session-private gateway. Model lifecycle, keys, and deployment paths remain host-only.
