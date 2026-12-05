# Inference Runtime API

## Host management

`connect_or_start("grasping", *, options=None, directory=None, timeout_s=300)` reuses a trusted local worker by Python environment, worker module, and options identity. Constructor resource paths become absolute before dispatch; `camera_config` keeps GraspGenerator's robot-directory-relative semantics. An explicit directory is private and belongs to one worker configuration. Default directories are user-private; deep home paths use a short private temporary root for Unix socket limits.

`client.connect_worker(model, *, worker_module, options=None, directory=None, timeout_s=300)` is the host-only lifecycle primitive for stage-owned worker modules. It is not available through the skill gateway.

`RuntimeClient.call(method, *args, **kwargs)` forwards trusted host requests. `status()` reports identity, PID, resource loads/load duration, network initialization, and completed request count. `warmup()` initializes resources. `close_client()` closes only the client; `stop()` explicitly stops its worker. Grasp weights load lazily on warmup/generation. `last_call_s` includes communication and queueing. Backend errors raise `RemoteError`; timeout does not cancel or retry an in-flight request. Do not stop workers owned by other callers.

## Session gateway

`InferenceGateway(path, *, grasping)` creates a context-managed private Unix socket and token. Only `generate` and `collision_vertices` are exposed. Configuration, lifecycle, and host paths remain private. Exit deletes the socket but does not close clients or stop models. Mount only this session's IPC directory into the isolated skill process.

```python
from pathlib import Path
from roboeden_inference_runtime import connect_or_start, InferenceGateway

client = connect_or_start("grasping", options=grasping_options)
try:
    with InferenceGateway(Path(ipc_directory) / "inference.sock", grasping=client) as gateway:
        run_skill_worker(gateway.path, gateway.token)
finally:
    client.close_client()
```

## Skill client

`InferenceSession(path, token, *, timeout_s=300)` is a data-only client. Each controller owns its session and last-call diagnostics.

- `generate(image, mask, camera_name, *, depth, T_world_camera, T_world_root, joints, seed=0, proposal_strategy="lazy", max_candidates=None, max_anchors=None, roll_samples=None)` returns `(camera_poses, scores)`. Inputs follow `GraspGenerator.generate`: aligned RGB/depth/Boolean mask, calibrated transforms, measured joints, and optional per-request sampling overrides. Updates `diagnostics` and cached gripper vertices.
- `collision_vertices()` returns an owned copy of static gripper geometry, requesting it on the first use when needed.

Tokens isolate sessions. Unknown operations, incorrect arity, unsupported keywords, object arrays, and oversized messages are rejected before reaching the backend. Numeric arrays use a bounded JSON encoding; Boolean arrays use lossless packbits and zlib. Messages are limited to 64 MiB, Boolean decode to 512 Mi elements, and other array decode to 64 MiB. Shape, dtype, and decompressed lengths are validated. Host and client use the same protocol version.
