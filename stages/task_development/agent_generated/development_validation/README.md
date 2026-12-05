# Development visual acceptance

Development-only adapter for source and target state acceptance using current robot RGB and descriptive task/target/retained conditions. The default reviewer is an independent Codex session using the local ChatGPT login. The reviewer receives no robot tools or simulator predicates.

After an operator has ended (including automatic return only when that call selected a flow boundary), obtain a fresh observation, then call `assess_observation(client, observation, target, camera_names=configured_robot_camera_names, operator_id=..., evidence_path=...)`. Explicitly select configured robot cameras. Only RGB is serialized; depth, poses and observation extras are not model inputs. The caller is responsible for freshness and observation identity. Additional AP may be required when conditions cannot be observed. Never treat `uncertain` as acceptance.

`target` has exactly these fields (all conditions, including retained conditions, must be listed):

```json
{
  "task": "Grasp the blue mug",
  "target_state": "Blue mug is held, lifted and upright",
  "conditions": [
    {"id": "held", "description": "Blue mug is visibly held by the robot gripper"},
    {"id": "lifted", "description": "Blue mug is lifted clear of its support"},
    {"id": "upright", "description": "Blue mug remains upright"}
  ]
}
```

Do not supply hidden poses, predicate values, reference answers or development action sequences in descriptions. The model judges every listed condition and cites visible evidence. Missing conditions, malformed/refused/incomplete responses, inconsistent aggregates and transport failures yield `uncertain`. A valid negative judgment yields `fail`. No retries or numeric predicate fallback are performed.

Run from the repository root with an authenticated local Codex installation:

```bash
python -m stages.task_development.agent_generated.development_validation.vlm_acceptance \
  --image current-robot-rgb.png --target target.json \
  --observation-id current-observation-id --operator-id E1 \
  --output acceptance.json
```

Python callers can pass `ChatGPTAcceptanceClient()` from `chatgpt_acceptance` to `assess_observation`. The default model is `gpt-6.2-astra` with `medium` reasoning. The receipt includes the reviewer thread and turn IDs when started. Use `--base-url` with `--api-key-env` or `--api-key-file` only for an explicit legacy Responses run.

Exit codes are 0 for pass, 1 for fail, and 2 for uncertain. Evidence contains image hashes, sizes and camera labels, model settings, observation and operator IDs, bounded target descriptions and hash, timestamps, latency, parsed results, and the reviewer identifiers available from the selected backend. Keep target and image artifacts with the receipt for reproducibility.

CPU tests, from repository root:

```bash
python -m pytest -q stages/task_development/agent_generated/development_validation/tests
```

## Development path ledger

`path_runner.PathRunner` is a host-side callback runner, not the product planner. Initialize a campaign-local directory with a path ID, initial state ID and source version. `run_operator` records the parent/target state IDs, operator/source versions, reuse-trial ID, execution kind, assistance scope and timestamps. Supply an execution callback returning a receipt path, and an acceptance callback that obtains fresh RGB and calls the adapter above. Callbacks are trusted host development code; do not return credentials or arbitrary tool payloads as receipts.

`registry.json` is atomically replaced; `events.jsonl` records starts, finishes and externally validated restorations. Persisted blocking begins before execution. Only a valid acceptance pass advances the state ID. Failures, uncertainty and exceptions leave the parent recorded and block another graph operator. Occlusion may be resolved by actual physical AP and `recover_with_observation`; this records parent/AP receipts and a new endpoint without restoration or replay. `current_state` is the last accepted logical node; `physical_observation_id` separately records the observed physical endpoint. `restore_parent` only records an actual externally performed, validated restoration receipt; it does not restore physics. An interrupted attempt remains blocked on restart. The ledger never claims checkpoint creation or physical restoration, and does not select skills, create task graphs, or expose development sequences to a product model.

For an explicitly configured flow, `run_operator(process_boundary=False, return_policy="explicit_boundaries", ...)` records the call policy and preserves pose through its execution callback. The runner does not trigger or duplicate automatic return: the action caller must pass `process_boundary` to the runtime. Use `True` only at a selected flow boundary. Acceptance follows the actual call endpoint (including return when requested). A fresh nonempty observation ID is required for each node; reuse of the previous accepted observation blocks advancement. Supply `expected_condition_ids` from that node's contract to enforce its complete condition set.

A reuse judgment is a separate assessment of another node contract at the same observed endpoint. Keep its result separate from the executed node result. Failure of E14 reuse at E13 does not invalidate E13 when E13 passes, and it does not permit pretending E14 executed. Do not advance the path on a failed or uncertain executed-node judgment.

`assess_reuse` handles E13-to-E14 scope reuse without executing an operator or requiring another camera frame. It requires a passed source attempt at the current endpoint, retains its action receipt and observation ID, and checks every reuse condition. Only a reuse pass advances the symbolic node. A fail or uncertain leaves the source accepted state unchanged; it is not a failed physical execution and does not validate the target. The callback must use the same source RGB. ID checks detect accidental repeated IDs but cannot prove freshness: capture timing, camera provenance and absence of intervening motion remain trusted caller responsibilities.

`recover_with_observation(..., recovery_kind="corrective_manipulation")` records a genuine corrective physical manipulation separately from `active_perception`. It retains the failed source attempt and recovery receipt; a later pass establishes the combined recovered endpoint, not direct success of the failed operator or its reuse mapping. The historical parameter `observation_action_receipt` holds the actual recovery action receipt for either kind.
