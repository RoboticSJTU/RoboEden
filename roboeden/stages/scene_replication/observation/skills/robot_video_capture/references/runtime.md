# Recorder lifecycle

## Start

Use the run's public endpoint, deployment capture config and [MCP reference](../../../mcps/capture/README.md). Prompt paths are repository-root-relative; resolve them before passing absolute paths to the tools.

1. The desktop capture launcher prepares the owner before starting the isolated agent. For a manual fresh launch, the recording window runs `"$PY" roboeden/services/functions/capture_session.py start --run "$CAPTURE" --public "$PUBLIC"` once from the repository root. Here `PY` is the project interpreter and `CAPTURE` / `PUBLIC` are absolute run and public endpoint paths. A ready bridge is not a recorder. Never start a second owner from inside the sandbox.
2. Call `capture_status()`: on `not_started`, use `get_observation()` to annotate visible targets in the initial wrist RGB, excluding the robot and supporting table. Save `objects_json` in this form: `{"objects":[{"object_id":"cup","name":"Blue cup","bbox_xyxy":[100,90,180,155]}]}`.
3. Call `start_capture` with the inventory, deployment config and a new output. No plan file or initial movement. `inventory_only=true` is not a completed capture. On an existing `running` or `exited` recorder, inspect status instead of starting again.

## Submit one action, then inspect

1. Wait for `capture.state="ready"`. Read the current token, source frame, measured camera poses, shot ranges and `last_action`. Inspect images with `get_capture_review`.
2. Submit one camera command, demonstration or finish with that token. **Queued does not mean executed.** For motion, wait for a new ready token and read `last_action.status`: `completed` or `not_executed` with a reason. During a demonstration, handle public replies as described in [coordination](coordination.md).
3. If `observe_box` reports an IK or route failure with `not_executed`, the camera did not move. Use the fresh token and current box to request another viewing angle for that object.
4. After a disconnect or interrupted execution, query status; never resubmit a lost token or replay uncertain motion. On `CaptureHostChangedError`, preserve the recording, release the stopped owner, and have the operator start a fresh capture run; never reuse the old inventory.

## Handoff and Interruption

- Resolve any open [clarification](coordination.md#clarify-without-moving). Call `finish_capture` only after reviewing a tracked overview and modeling footage for every inventory object. For the existing Reconstruction index, `model_frames` bookmarks a useful wrist source frame inside each object's labeled track video (e.g. `{"cup":42,"plate":47}`). These are video references, not separate deliverables.
- `keep_ranges` uses half-open absolute source intervals. Keep continuous video, including actual motion; `[]` discards a shot. The recorder keeps calibration frame 0, excludes positioning previews, and retains full tracks and demonstrations unless trimmed. A bookmark must remain inside the retained interval. After a rejected finish, inspect the reason and use the new ready token.
- Poll until `status="exited"` and inspect `result.status`. Hand Reconstruction **`recording/`**, not `recording.work/`: labeled videos, dense RGB-D, measured poses, calibration, initial RGB/boxes and public robot deployment. `model_images.json` points to selected PNGs; `segments.json` maps edited frame IDs to source frames and identifies demonstrated parts. If questions were asked, `articulation_dialogue.json` preserves the answers or withdrawals separately from the motion evidence.
- `stop_capture` interrupts the recorder, not the host. Preserve committed frames and receipts; report incomplete coverage. After exit the recording window releases the owner with `"$PY" roboeden/services/functions/capture_session.py release --run "$CAPTURE" --public "$PUBLIC"`. Release also tells the matching demonstrator that the session has ended; no separate chat message or user stop is needed. Never restart a previously used run because its socket disappeared.
- Offline recovery after recorder exit restores committed indices only, not motion or an approved delivery: `"$PY" -m roboeden_capture.recording "$WORK"`, where `WORK` is the recording work directory.
- For a robot capture, the journal records the selected camera profile, robot definition, source URDF hashes and measured joint order before frame 0. The delivery verifies both world-fixed and link-mounted views against the source URDF on every retained frame and publishes `frame_binding.json`. A mismatch blocks readiness. Preserve the original measurements; do not substitute the project default profile.
