# Private Host Runtime

Scene and robot choices are explicit inputs; `runtime/robot.toml` selects the robot profile. Use new private/public output directories. Production capture reads only the public endpoint, calibration and observations.

## Start

For a desktop launch, use the unchanged `desktop_start.py demo` entry from the repository root. Pass the supplied deployment arguments after `--`. Omit optional overrides when not supplied. Native SceneDefinition input needs no `--scene-builder`. When a demo config is supplied, append `--demo-config` with the supplied file path. Demonstrations remain idle until requested. `--seed`, `--control-freq` and `--physics-freq` remain available.

The entry starts a transient systemd user **service**, not a child that depends on the chat or its terminal. A reachable user service manager is required (as for the scene capture owner). Startup publishes `bridge_ready.json`, initial images, calibration and `bridge.sock`. Report Ready only after the read-only socket probe succeeds. Keep serving requests in this chat; do not start a second service or the capture owner.

## Monitor, Recover, and Stop

From the repository root, use the installed project Python and the same private run path:

```bash
python roboeden/simulation/tools/scene_service.py status "$PRIVATE"
python roboeden/simulation/tools/scene_service.py stop "$PRIVATE"
```

Use `status` after an endpoint error or restart and to identify the current instance before dispatching a motion directive. For speech, use the cached instance-specific control directory while the ready marker still identifies that instance; do not wait for a busy robot socket. Do not poll systemd or the bridge to look for dialogue. `listening: true` requires a protocol reply from the advertised `host_instance`; a ready file alone is not proof. A failed probe while a trajectory owns the single connection can mean the endpoint is busy. Do not signal an active process based on a single failed probe. Use `journalctl --user -u <unit>` with the unit returned by `status` to diagnose exit and restart events.

An unexpected exit is retried after two seconds, subject to a four-start limit within 60 seconds. Each restart loads initial simulation state and opens a new host instance behind the same public address. It does not restore the previous world state. The host posts the reset to public dialogue. The Scene observation owner is bound to its original instance and cannot acquire or move the replacement world. Preserve the old recording, release its capture owner, and have the operator start a separate fresh Scene observation run against the public endpoint. Never resume an interrupted demonstration, reuse initial observations or replay a motion. If retries are exhausted, report the failure and inspect the service journal; do not run `serve_scene.py` as a fallback.

When capture releases the interface, its owner posts the end of the session. The matching host exits without restarting; the watcher returns `session: ended`. Acknowledge once and **end this chat turn**. Do not start another watcher or wait for manual confirmation. For an explicit user stop, use `stop` on this run's service if still active. An explicit service stop cancels restart; signalling the worker alone does not. Preserve prior private controls and recordings.

## Execute and Record

The public endpoint receives complete trajectories and dispatches them in order. Each executed command returns measured RGB-D and robot state to the capture recorder. No host-side collision approval, tracking convergence, stale-observation gate, settling wait or result review is added. Message parsing, file ownership, explicit stop and transport-error handling remain infrastructure, not scene or motion acceptance.

Do not advance the simulation just to poll messages. During a requested demonstration, capture's hold-command trajectories supply the simulation ticks and recording stream. Listening for dialogue and answering a question require neither a trajectory nor a fresh frame.

## Wait for a request

After Ready, run the returned `watch_dialogue` command. It watches the public transcript, not a sleep timer, service log or robot socket. Equivalently, with `PUBLIC` set to the run's public directory, run:

```bash
python -m roboeden_runtime.dialogue "$PUBLIC/coordination/dialogue.md" --after "$CURSOR" --timeout 30 --until-release
```

Use byte cursor 0 on the first read; then carry forward the returned `cursor`. The call returns as soon as new text appears, even if the file did not exist yet. Interpret the new `text` immediately. A quiet timeout means listen again unless the result says `session: ended`. A completed demonstration is not a session release. After reconnect, reread context as needed; do not replay old requests. A host restart invalidates prior-world requests.

**Information only:** use the current private `scene_control/scene_info.json`: `joint_travel` gives configured limits, units, the reset position and positive world axis at reset for supported joints, `interlocked_joint_pairs` gives explicit coupled sequences, and `demonstration_enabled` says whether this deployment can actuate. Identify only the parts asked about. Describe directions in terms the person can recognize, translations in cm and rotations in degrees when known. Distinguish the configured range from travel remaining at the current pose and from actual clearance. A null bound is not a finite travel estimate. If a fact cannot be established or no driver is available, say so; do not guess, move anything or publish private files.

Write a fresh private directive atomically (temporary file then rename); do not overwrite an unconsumed action. For a question use `{"action_id":"answer-001","action":"say","source_message":"Original question","message":"Answer about the named part; no movement requested."}`. Speech is delivered even while the scene is parked. Check it appeared once in public dialogue and go back to listening; do not wait for a simulation tick.

## Operate Requested Joints

The public exchange is speech, not a control form. A request identifies the visible part and object; the standard cycle goes through the prevalidated stroke and returns. Do not ask for distances, a second go-ahead or an obstruction-triggered stop. Do not move the camera.

- **Familiar request:** the host recognizes its standard request and exact, unambiguous object/part names (including private deployment aliases). It promptly says what it is starting, drives only those joints on the recorder's held steps, and says when it finishes or fails. No agent action is needed. Published speech contains no private joint IDs, geometry, numeric request tokens or outcome inspection.
- **Unfamiliar name:** the private `scene_control/spoken_demo.json` will show `needs_mapping` with the subject. Map the visible object/parts using private context, without reconfirming their travel. Write `action.json` atomically: `{"action":"map_demo","action_id":"unique","turn":"id from spoken_demo.json","source_message":"Original words","object_id":"private_target","joint_names":["requested_joint"]}`. If you cannot identify the object, ask a short question. To decline an unsupported request use `decline_demo` with the same turn and source, not a guessed joint. Unless the turn needs mapping, do not write a second directive.
- **Unscripted speech:** humans may phrase a request or response freely. Interpret it in context rather than guessing from a keyword. For an independently authorized legacy prose request outside a standard turn, the private `start_demo` directive uses `source_message`, `plan_description` and `private_request` (request ID, revision, object ID and exact joint names). An informational question is never motion authorization.

The host starts reading at the current transcript end on startup. For the fast path it checks that the recorder still owns the particular spoken turn before moving; a departed recorder or a restarted world cannot resume it. Keep any explicitly interlocked parts together. A completion notice means execution ended, not a new geometric certification.

This simulated environment does not prescribe real-hardware control policies.
