# Saving and restoring simulation state

A development tool for returning to a pre-action state to continue debugging; not a robot skill and not exposed to the product planner/MCP. Operates only on the specified host, without resetting the scene or replaying an action prefix.

## Common operations

Use a Python environment with runtime installed. End the current skill client first and wait for in-flight actions to finish; **disconnect only the client, not the simulation host**. Both save and restore check the client occupancy lock.

```bash
SESSION=runs/task_development/pb001/session.json
python -B -m roboeden_runtime.hosting.checkpoint --session-file "$SESSION" save parent
python -B -m roboeden_runtime.hosting.checkpoint --session-file "$SESSION" list
python -B -m roboeden_runtime.hosting.checkpoint --session-file "$SESSION" restore parent
```

- The ordinary host automatically saves `C0` at startup. After each successful action, save another name to retain distinct predecessor final states.
- Names are limited to 1–64 letters, digits, underscores, or hyphens; existing checkpoints are not overwritten.
- Reconnect the skill client after restoration and replan from the new observation. Saved held-object estimates are retained but do not thereby become "confirmed stable grasps."
- Without `--session-file`, the default session location matches the host's. After reinstalling runtime, the equivalent `roboeden-checkpoint` command is also available.
- The CLI outputs JSON; exit code 0 means success, nonzero means failure. Timeouts/disconnections do not imply that an operation was not executed: inspect checkpoint lists and host events first, rather than blindly retrying.

Python development scripts can use the same entry point:

```python
from roboeden_runtime.hosting.checkpoint import request_checkpoint

saved = request_checkpoint("runs/task_development/pb001/session.json", "save", "parent")
restored = request_checkpoint("runs/task_development/pb001/session.json", "restore", "parent")
```

## Restoration after a host restart

Requires **identical resources, engine and runtime code, and native topology/entity IDs**. Reuse the original campaign config and product copy; only the host output directory is new. Restoration material is self-contained; no separate environment manifest is needed:

```bash
python -B -m roboeden_runtime.hosting.host \
  --agent-config runs/task_development/pb001/agent_config.toml \
  --scene-package runs/reconstruction/pb001/agent_bundle \
  --session-file runs/task_development/pb001/session.json \
  --output runs/task_development/pb001/host-recovery \
  --resume-checkpoint runs/task_development/pb001/host/checkpoints/parent
```

The new output directory must not exist. The host first rebuilds the same structure, then applies the native snapshot and verifies state; it does not rerun the task from its initial state. The imported local name is `resumed`, without overwriting the original checkpoint. Mismatches fail startup; no approximate migration or silent reset occurs.

Use only trusted local checkpoints. The current format is schema 2; schema 1 in old backups is not automatically compatible, and original files remain unchanged.

## Saved scope and restoration safeguards

| Scope | Behavior |
|---|---|
| Physical world | Native PhysX state: rigid-body poses/velocities, robot and furniture joints, root states, drive targets/parameters, joint forces, control targets, and simulation counters |
| Software state | The complete skill `control/memory/`, including held-object geometry and estimates; historical logs are not rolled back |
| Observations and plans | Capture actual RGB-D after restoration, generate a new observation identity, and invalidate old caches/plans; actions using old identities are rejected |
| Integrity | File checksums, resource/engine/source binding, and topology checks; read back and verify each item after application, with floating-point tolerance `atol=rtol=1e-6` |
| Failures | Validate before modifying the world; any failure after modification blocks observations and actions until a successful restoration or host restart |

Limited to SAPIEN CPU PhysX with fixed scene structure and physics configuration. Do not add/remove entities or change collision geometry/mass/materials and restore as if the scene were unchanged; external drive/distance constraints are explicitly rejected. Retaining native snapshots does not guarantee contact-solver warm starts or bitwise determinism. Whether a real held object remains stable after restoration still requires execution evidence from the relevant action.

Restoration does not roll back planner conversations; do not secretly roll back the world during an autonomous task session and continue using the original plan.

## Artifacts and troubleshooting

Checkpoints are stored in the host output's `checkpoints/<name>/`: `checkpoint.json`, `physics.bin`, `manifest.json`, and optional `memory/`. The directory is published only after a successful save. `checkpoint_events.jsonl` records saves, restores, imports, and mid-restoration failures, including times and observation identities.

| Error | Resolution |
|---|---|
| `checkpoint_requires_disconnected_controller` | End the current skill client normally, then operate; do not delete lock files |
| `checkpoint_already_exists` | Use a new name and retain the existing predecessor state |
| `checkpoint_integrity_mismatch` | Files are damaged or modified; use an intact copy and do not bypass checks by changing checksums |
| `checkpoint_resource_or_engine_mismatch` / `checkpoint_topology_mismatch` | Use a host with matching resources, code, and engine; do not force imports |
| `checkpoint_restore_failed` | Inspect the original error in events; fix the cause and restore a valid checkpoint, or restart the host |
| `checkpoint_unavailable_restart_updated_host` | The original host lacks this tool; switch to an updated host at an appropriate boundary |

## Validation and provenance

CPU regressions (without starting simulation):

```bash
python -B -m unittest discover -s runtime/libraries/runtime/tests -v
```

This standalone seed validation is not a Stage 3 campaign. Actual simulation validation uses a separate new output directory and explicitly perturbs physical state; it does not run skill inference or task campaigns:

```bash
python -B runtime/libraries/runtime/tests/verify_checkpoint.py \
  --agent-config roboeden/stages/skill_learning/seed/config.toml \
  --scene-package runtime/resources/scenes/default \
  --output runs/validation/checkpoint/roundtrip
```

Run the same command in another process with a new `--output` and `--resume-checkpoint runs/validation/checkpoint/roundtrip/checkpoints/parent` to validate cross-process restoration. Outputs are `verification.json` and images of saved/perturbed/restored states. Held-object files use explicitly labeled software test data, not evidence of a real grasp.

The implementation was extracted from `runtime/libraries/runtime/src/roboeden_runtime/hosting/checkpoint.py` in the `20261108T163354-damped-door` backup. It retains native physics restoration, removes task-specific assistance and external environment-manifest dependencies, and adds integrity checks, state readback, failure isolation, and a unified CLI.
