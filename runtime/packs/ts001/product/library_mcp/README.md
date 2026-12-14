# MCP Robot Skills

`action_skills` exposes manipulation and active_perception action tools. The seed registers exactly these three tools:

| Tool | Implementation | Behavior |
|---|---|---|
| `view_localized_target` | `active_perception/view_localized_target.py` | Locate a target using current valid depth and move the wrist camera |
| `grasp_with_vertical_lift` | `manipulation/grasp_with_vertical_lift.py` | Basic grasp example with a near-vertical lift (up to 15°). Design a different action skill for additional grasp requirements. |
| `place_on_horizontal_surface` | `manipulation/place_on_horizontal_surface.py` | Place held objects on flat tabletops only. Design a different action for any other situation. |

Each action plans its trajectory before submitting it once. Results include execution status and public-camera RGB.

The Python package is `action_skills`, the command is `action-skills`, and the Codex MCP service is `roboeden-skills`. Source lives in `src/action_skills/`; each category's `tools.py` registers tools, and `server.py` assembles the service.

## Calling Through Codex

[Install the three source packages](../../../README.md#installation), then register the Codex service using the selected Python environment's resolved executable:

```bash
codex mcp add roboeden-skills -- "$(command -v python)" -I -B -m roboeden_runtime.hosting.launch
```

Start the host from the repository root in the RoboEden environment:

```bash
python -B -m roboeden_runtime.hosting.host --output "runs/task_development/session-$(date +%Y%m%d-%H%M%S)"
```

After `Ready` appears, keep the host running and reload MCP in Codex or start a new client session. The agent directly uses discovered tools without importing Python, starting skill processes, or managing connection tokens.

| MCP tool | Example JSON arguments |
|---|---|
| `view_localized_target` | `{"target_prompt":"blue bowl","target_hints":[{"camera_id":"external","bbox_xyxy":[0.2,0.3,0.4,0.6]}]}` |
| `grasp_with_vertical_lift` | `{"target_prompt":"blue bowl","target_hints":[{"camera_id":"external","bbox_xyxy":[0.2,0.3,0.4,0.6]}]}` |
| `place_on_horizontal_surface` | `{"destination":"table","destination_hints":[{"camera_id":"external","bbox_xyxy":[0.5,0.6,0.7,0.8]}]}` |

These are independent argument examples, not a prescribed sequence. Replace example boxes and camera IDs with observations from the current images. `place_on_horizontal_surface` uses the current held-object estimate without naming the object again. `destination` specifies the placement surface; the current-image destination boxes are required even if the label is omitted.

After disconnecting the client, stop the host:

```bash
python -B -m roboeden_runtime.hosting.host --stop
```

See [host usage](../../../../libraries/runtime/README.md) for other clients and custom sessions.

## Configuration and Host Integration

Sampling, motion distances, and observation angles are configured in [config.toml](src/action_skills/config.toml), not MCP inputs. See [API](docs/api.md) for full parameters, feedback, and logs.

A custom host supplies the robot session socket, inference service, resource configuration, and writable output directory:

```bash
python -B -m action_skills.server \
  --socket runs/task_development/host-001/bridge.sock \
  --inference-socket runs/task_development/host-001/inference.sock \
  --agent-config stages/task_development/agent_generated/config.toml \
  --output runs/task_development/host-001/control \
  --log-dir runs/task_development/host-001/control/logs
```

This low-level example uses the seed for a standalone check. In Stage 3 or 4, use the session-bound launcher above: it mounts and imports only the product source paths of that run.

The host supplies `ROBOEDEN_BRIDGE_TOKEN` and `ROBOEDEN_INFERENCE_TOKEN` through environment variables. `--diagnostics` additionally saves perception/planning arrays and enables collision-failure diagnostics; basic logs and phase timings are always recorded.

See [skill implementation](docs/development.md) for internal calls.

## Regression Checks

From the repository root, using Python with project dependencies installed:

```bash
python -B -m unittest discover -s stages/task_development/agent_generated/library_mcp/tests -v
```

Checks camera isolation and current held-object interfaces; it starts no simulation, inference, or robot actions.

### Pre-submission deadline

Every MCP skill has 30 seconds to submit its first trajectory. If it does not,
the caller receives the usual `not_executed` status, a timeout reason, and the
unchanged current RGB image from each configured robot camera in the normal
`Observation: final` group. The expired call cannot submit a trajectory later.
Once submission is granted, execution, recording and automatic return are not
timed by this limit. The host holds a single controller lease. A native planning
batch may need to unwind before the next controller call; it cannot move the arm.
