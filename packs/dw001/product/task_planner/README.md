# Live Task Planner Example

Each task uses one Codex thread, action MCP worker, and robot session. The model reads the instruction and current RGB, selects one action at a time, and uses returned status and phase-labeled RGB (before and after an automatic return attempt, otherwise final views only) to decide what to do next until completion or stopping. The runner handles communication and records; it supplies no reference action sequence.

## Files and Dependencies

| File | Contents |
|---|---|
| `run.py` | Initial images, model configuration, action integration, task loop, and records |
| `transport.py` | JSON-RPC communication with local Codex app-server |
| `prompt.md` | Task-planning instructions for the model |
| `experience.md` | Initially empty; campaign-local usage lessons may be added during development |
| `config.toml` | Host-configured model, reasoning effort, and time budget |

Requires Python 3.11, installed `roboeden_runtime` and `action_skills`, and an authenticated local `codex`. Model names come from the local Codex model catalog. See the [package entry point](../../../README.md#installation) for installation and robot-host dependencies.

## Running

Use the campaign's bound [runtime host](../../../../libraries/runtime/README.md#starting-the-host). After `Ready`, pass the selected run copy and that host's information to the launcher:

```bash
DEV=runs/task_development/pb001
python -B -m roboeden_runtime.hosting.planner \
  --agent-generated "$DEV/agent_generated" \
  --host-info "$DEV/host/host.json" \
  --operator-contract "$DEV/current_operator.json" \
  --output "$DEV/task-001"
```

The launcher uses the copy’s planner, prompts and local skill registry. Use fresh output directories for each task. Tasks start from the host's current cached observation without resetting the scene. `--config` selects another planner TOML; its parameters are not action inputs. Coordinate any host shutdown with the campaign operator.

## Inputs, Actions, and Termination

The runner connects through `session_file` in `host.json` and reads all cached camera observations with `RobotSessionClient.get_observation()` without advancing simulation. The model receives the instruction and camera-labeled RGB, not private tokens, depth, or robot state.

The runner builds the action allowlist from local `action_skills` MCP registration without initializing the robot or inference models, then verifies that the task connection exposes exactly those tools. See [skill API](../library_mcp/docs/api.md) for arguments and returns. Action controllers manage observations and held-object memory. MCP configuration binds only to this task thread; tool discovery reuses the connection. Within one turn, the model calls actions sequentially, waiting for each return before deciding.

The runner uses `prompt.md` alone until the run-local `experience.md` has content, then appends that experience and saves it as this run's `prompt.md`. The model uses isolated Codex configuration without inheriting the user's other MCPs, plugins, or repository instructions. The runner disables shell, editing, browser, file-image reading, and multi-agent capabilities, approves only allowlisted robot actions, and rejects extra host interaction requests.

The seed planner has no prescribed action sequence or fallback. It chooses among the tools exposed by its current deployment; no assistance tool is assumed.

The final JSON is the model's task conclusion, not an MCP call:

```json
{"status":"completed","reason":"The images show the bowl off the table and held in the gripper."}
```

`completed` means the model judges the task complete; `stopped` means it stopped. An action's `completed` only means trajectory execution ended. The runner records timeouts, connection errors, and human interruptions as `stopped` without automatically replaying actions.

`max_wall_seconds` is both the task time budget and the wait limit for each submitted action. An action may finish after the task budget expires; if its receipt is still missing after the wait, it is marked `action_outcome_unknown`. The runner closes its own connections on exit, not the robot host or shared inference services.

## Records

Records are written outside the packages to the directory supplied by `--output`:

| File | Contents |
|---|---|
| `input.json`, `initial/` | Instruction, actual cached RGB, step number, and observation ID |
| `session.json` | Thread ID, turn ID, and robot session reference |
| `configuration.json`, `model-catalog.json`, `prompt.md` | Run configuration and prompt |
| `tools.json` | Actual MCP tool discovery results |
| `events.jsonl`, `actions.json`, `images/` | Action inputs, returns, durations, and images; no hidden reasoning |
| `result.json` | Task status, reason, duration, and conclusion source (planner or host) |
| `app-server.log`, `cleanup.json` | Process log; separate `cleanup.json` if cleanup fails |
| `codex-home/` | Task thread; authentication files link to the existing user login |

The task conclusion is saved before connections close; cleanup errors do not overwrite it. [Host logs](../library_mcp/docs/api.md#host-logs) record execution data such as trajectories and point clouds.

## Stage 4 Original-Environment Testing

[Stage 4](../../../../stages/evaluation/README.md) snapshots its explicitly selected source into the evaluation run and invokes this runner from that copy through the same launcher. Its host information supplies fixed task output, a skill-call limit, and an external-stop path. The runner manages termination, not action selection. Reaching the call limit returns `stopped/action_limit_reached`; external stop interrupts the turn, preserving `action_outcome_unknown` for actions without receipts. The MCP side independently enforces the host limit before dispatch; reconnecting cannot reset it. Ordinary hosts without these fields retain the original flow.

The product receives only its task instruction, actual configured robot RGB, discoverable registered tools and generic skill experience. Do not supply development node contracts, checkpoints, successful action sequences or VLM validation answers as product inputs. Independent L4 begins from the authorized same-version initial/shared state only after all required L3 development closes.

## Optional Responses provider

The existing authenticated Codex provider remains the default. A campaign TOML may additionally contain:

```toml
[provider]
base_url = "http://host:port/v1"
api_key_env = "CAMPAIGN_PLANNER_KEY"
```

Set that variable in the runner's process environment using private host-side credential handling. Do not put a key in TOML, argv, prompts or reports. The runner passes a Responses provider declaration to Codex, disables OpenAI login requirements for this provider, and retains the same model, tool isolation and single-thread task loop. Only the variable name is saved in run configuration. For a custom provider, the runner reads bundled Codex model metadata without login or remote catalog refresh and selects direct sequential tools; a populated user catalog cache is not required. The endpoint must support the requested model, image inputs, reasoning and tool calls. CPU configuration tests do not verify those live capabilities.

## Operator-scoped development
Development now requires `--operator-contract current_operator.json`. The contract contains only `scene_id`, `operator_id`, `source_node`, `target_node`, `instruction`, `precondition`, and the full `target_state`. The host captures current RGB; tool descriptions supply skill applicability and experience remains generic. No whole-task objective or next operator is forwarded.

`run_task` callers use `operator_contract` for development or `whole_task_benchmark=True` for whole-task execution. The CLI accepts `--instruction` for Stage 4 hosts with evaluation controls. Other whole-task CLI runs require `--whole-task-benchmark --instruction`. Old whole-task records provide benchmark evidence only.

A planner completion is `awaiting_vlm_acceptance`, never permission to advance. The coordinator supplies actual endpoint action/observation/image hashes and an independent VLM assessment to `operator_contract.acceptance_gate`. The assessment binds scene/operator/target node/full target formula, includes complete target coverage and per-condition verdicts. Only full PASS returns `advance=True`. Missing, stale, failed or uncertain evidence blocks advancement. The helper validates the receipt; it does not itself call VLM or authenticate an external assessor. Runtime callers must obtain receipts from the actual capture/assessor, not planner self-report.

Assistance which skips a target node requires explicit coordinator replanning, not an operator success. Operator-scope prompting and acceptance checks do not constitute a tool-level action firewall. Existing campaign VLM adapters still require integration with this new gate; no live operator-gated campaign pass is claimed by the CPU tests.

Operator-contract runs default to physical-only tools and exclude `human_help_*` assistance. Set the boolean `allow_assistance` explicitly to opt into assistance; whole-task benchmark defaults remain unchanged. The policy also filters supplied MCP configurations and overrides general assistance prompt guidance. Assisted outcomes must still be labeled separately from physical success.
