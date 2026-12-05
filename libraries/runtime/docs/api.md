# Runtime API

The package root exports `RobotSession`, `TimingRecorder`, and `ModuleCache`; import other interfaces from their submodules.

## Resource configuration

```python
from roboeden_runtime.configuration import load_runtime_configuration

runtime = load_runtime_configuration("stages/task_development/agent_generated/config.toml")
```

Relative paths resolve against the TOML directory. Results include robot/camera configuration, shared-library configuration, inference code and weight paths, and depth margins; `robot_dir` is the robot directory, and `grasping_options()` supplies grasp-generator parameters.

## Scenes and hosts

`hosting.scene.setup(package, runtime)` reads a scene package and returns a `SceneDefinition`, a reset callback, and host provenance information. Model positions use `T_world_object = T_world_base @ T_base_object`; furniture root transforms follow the same rule, while gravity and lighting directions use rotation only. The reset callback sets contact materials, joint friction, and lighting.

`hosting.host` creates a simulation host from configuration or `--scene-package`, saves `host.json`, and publishes a session file; `hosting.launch --session-file PATH` reads connection information and starts an isolated skill MCP. See [host usage](../README.md#starting-the-host) for command examples.

## Development checkpoints

`hosting.checkpoint.request_checkpoint(session_file, operation, name=None)` supports `save`, `restore`, and `list`; the first two require a name. It returns a result dictionary and raises on failure. Operations run on the host thread through a separate private socket; disconnect skill clients first. `save` returns the checkpoint path and observation identity, `restore` returns a new identity and a reconnection requirement, and `list` returns checkpoint summaries. See [save and restore](checkpoints.md) for commands, restoration scope, and limitations.

## Robot sessions

The host creates a session after initialization:

```python
from roboeden_runtime import RobotSession

initial = bridge.reset(seed=0)
session = RobotSession(bridge, initial_observation=initial)
observation = session.get_observation()
receipt = session.execute_trajectory(commands)
```

Ordinary robot actions use two interfaces:

| Method | Behavior |
|---|---|
| `get_observation()` | Return a `roboeden_simulator_bridge.Observation` containing all cameras: the initial cache or the last executed step's cache, without rereading the bridge |
| `execute_trajectory(positions)` | Accept a `(N, arm_dof + 1)` command matrix, execute one control step per row, and update the observation cache |

A simulation deployment may inject named assistance callbacks at session construction; the Stage 3 seed supplies none. The socket validates the token, strict fields, and `expected_observation_id`; a successful intervention refreshes the observation identity to invalidate old plans. This optional host-side capability is not a robot action and cannot be used on real hardware.

Commands follow the arm-joint-name ordering in observations; the last column is normalized gripper opening, 0 closed and 1 open. The execution loop only sends commands and records results; it inserts no perception, collision checking, or replanning. Session construction may supply `on_step` as a host recording/logging callback.

`recording_only_steps=True` opts into a bridge's advertised `supports_recording_steps` capability. Here `on_step` receives a `RecordingFrame` (RGB images, step index, simulation time), not a full observation. The session materializes current RGB-D once on completion, stop, truncation, or failure; a failed final capture invalidates the cache rather than returning stale data. Unsupported backends and bridges with dense `OutputConfig` recording fall back to ordinary steps. The option defaults to false; only the simulation action host enables it, not Stage 1 capture. Public receipts and observations are unchanged.

The shared simulation action host (including Stage 3 and Stage 4) preflights RGB readback before Ready. `host.json.initial_recording_rgb` reports `"cuda"` or `"cpu"` at startup. Set `recording_rgb = "cpu"` in the deployment TOML’s `[simulation]` table to force CPU; the default is `"auto"`. Only intermediate color packing and transfer change, not camera selection, frame rate, encoder, final observations, or clip finalization. Existing host processes are not hot-upgraded; exact-build checkpoint restore still requires matching sources.

Before execution, the command column count is checked against the current robot joint count. Sending stops on backend exceptions or reported episode termination; if commands remain, status is `interrupted`, with no resend or replanning. Episode termination is not equivalent to task success.

Execution receipts include `status` (`completed` or `interrupted`), `completed_steps`, `total_steps`, `command_outcome_unknown`, `truncated`, `recording_errors`, and the final step's `observation`. `truncated` indicates backend-reported terminated or truncated; backend exceptions also record `error_type`. This internal receipt is separate from [MCP feedback](../../../stages/task_development/agent_generated/library_mcp/docs/api.md#planner-feedback).

The simulation host additionally supplies `recording` with `recording_id`, a host-output-relative `manifest` path, recording `status`, and `errors`. The referenced per-camera trajectory videos are closed before the receipt returns. Action logs preserve this field in `executions[]`, including the separate automatic return. Product MCP feedback remains final RGB/status only. See [immediate video review](../README.md#immediate-action-video-review).

## Interprocess communication

The host connects the session to a local socket:

```python
from functools import partial
from roboeden_runtime.bridge import ObservationBridgeHost
from roboeden_runtime.observation import observation_payload

host = ObservationBridgeHost(
    session,
    socket_path,
    token=token,
    camera_names=None,
    project_observation=partial(observation_payload, binary=True),
)
```

The host loops over `poll()` and calls `close()` at shutdown; `camera_names=None` transfers all cameras. Skills use the same two interfaces through a proxy:

```python
from roboeden_runtime.observation import RobotSessionClient

robot = RobotSessionClient(socket_path, token)
observation = robot.get_observation()
receipt = robot.execute_trajectory(commands)
```

Proxy observation `extras` include `observation_id` and `truncated`, allowing host-side observation-revision checks before submission. During execution, RGB-D updates the host cache and is transmitted only when the full trajectory returns or an observation is read. Create a new session for each new episode.

`observation_payload` / `decode_observation` transfer only public images and robot state; depth travels as float32, preserving original values and missing-data values without reclipping or zeroing. Camera valid-depth ranges participate only in observation-pose computation. `png_bytes` encodes RGB images.

`wire.send_message/receive_message` use JSON metadata and raw binary blocks, with a 64 MiB message limit and a 1 MiB JSON-header limit.

## Action logs

`action_log.ActionLog(root, action, request)` records action history and individual calls:

- `phase(name)`: phase transitions.
- `record(name, value)`: JSON records.
- `trajectory(...)`: complete commands and phase boundaries.
- `finish(record)`: full results and history end events.

The host specifies locations; logging errors go to stderr without changing action status. See [host logs](../../../stages/task_development/agent_generated/library_mcp/docs/api.md#host-logs) for directory structure.

## Lifecycle and isolation

`process.host_lifecycle(output)` locks the output directory and records startup, completion, or cancellation. Keep bridge, inference, and recording resources inside this context so SIGINT/SIGTERM-triggered `RunCancelled` closes resources normally.

`isolation.isolated_command(argv, *, reads, writes, cwd, environment=None)` only constructs a bubblewrap command. The host supplies read-only resources, writable directories, and environment variables and separates public data from private scene resources.

## Optional timing and caching

`TimingRecorder(path)` stores nested-phase start/end events in JSONL. `span(stage, ...)` is a context manager, and `call(stage, function, *args, timing=None, **kwargs)` wraps function calls. Each process uses a separate file; nested durations cannot simply be summed.

`ModuleCache(directory, *, partition, module, signature, origin)` caches perception-module bytes; `get_or_compute(inputs, compute, validate=None)` returns `(bytes, metadata)`. Cache keys depend on input data and the SHA-256 `signature`; skills supply images, calibration, and parameters, while the host supplies model and preprocessing implementation identifiers.

MCP enables caching through `ROBOEDEN_MODULE_CACHE` and specifies partition, implementation identifier, and provenance through `ROBOEDEN_CACHE_PARTITION`, `ROBOEDEN_SAM_SIGNATURE`, and `ROBOEDEN_RUN_ORIGIN`. The cache stores only derived data readable by skills.
