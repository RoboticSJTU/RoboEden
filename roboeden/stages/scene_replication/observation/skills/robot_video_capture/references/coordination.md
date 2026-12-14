# Coordinate with the demonstrator

Use the run's public `coordination/dialogue.md` or talk to the on-site person. Both sides interpret ordinary language. Do not infer intent from keywords, inspect private scene files, or ask the person to use protocol tokens.

## Clarify without moving

The scene's standard joint strokes have already been checked. **Do not ask for travel limits, independence, collision monitoring or permission to run the normal cycle.** If it is genuinely unclear *which visible part* is meant, ask once in ordinary language, without requesting motion. Continue useful modeling videos while waiting.

Use the following helper with `WORK` set to `working_directory` from `capture_status` and `PY` to the project interpreter. It tracks a question without consuming the ready token, ticking the scene or authorizing a demonstration.

```bash
"$PY" -m roboeden_capture.clarification "$WORK" ask "By the lower tray, do you mean the one with the wooden handle?"
# Continue useful modeling videos. Read a reply when available or wait briefly for new prose:
"$PY" -m roboeden_capture.clarification "$WORK" read --timeout 30
"$PY" -m roboeden_capture.clarification "$WORK" resolve "Exact relevant text from the subsequent public reply"
```

One question may cover several parts. Interpret the reply in context; if partial, resolve the answered exchange and ask about the remaining parts. For verbal feedback, transcribe the person's reply in the public dialogue before resolving. A fixed, unavailable or unknown part is a valid explicit answer, not an executed demo. Configured travel is not a guarantee of visibility or clearance.

An unanswered question stays pending across camera commands and reconnects. A quiet wait is **not** a refusal: check the dialogue again, not the pose. If the demonstrator is unreachable, tell the operator while the session is live. Do not finish as if the motion were covered. If new public evidence makes the question unnecessary or the operator changes the scope, use `withdraw "concrete reason"` instead of claiming a reply. Report any gap; elapsed time alone is not a reason. On stop or host change preserve the evidence; do not retry in the replacement world.

## Record the demonstration

1. Park the camera where it can see the action and the whole arm is clear. The prevalidated part travel does not position the robot. If necessary, use `observe_box` first.
2. Call `record_demonstration(token, segment_id, object_id, part_ids, clearance_confirmed=true)` with the visible parts. The recorder saves the parked reference and asks **one short natural-language request**, e.g. “Please demonstrate the basket on the white air fryer.” There is no free-text conditions field: the standard demonstration includes the return. Do not send a second request.
3. **Simulated demonstrator:** listen for a naturally worded start/finish from the demonstrator. For known names the host replies directly and the recorder follows these spoken notices automatically, without agent transcription. While the simulator is waiting to start, nothing moves or accumulates in the video. Review the returned clip once status is ready. Do not copy routine replies into control files.
4. **On-site person or free-form feedback:** people can respond in their own words. For responses not handled automatically, the capture agent interprets the actual speech and writes its *own* `$WORK/capture_control/interpreted_reply.json` atomically: copy `request_id` and `revision` from `pending.json`, cite the original `source_message`, and set `status` to `waiting`, `accepted`, `running`, `complete`, `needs_retreat`, `blocked_scene` or `failed`. An on-site recorder captures continuously, including the onset. No ID, special wording or file is requested from the person.

Silence, timeouts and descriptions of travel are not proof of completion. Review the motion itself; preserve incomplete footage and do not replay uncertain actions. Follow on-site safety procedures on hardware.
