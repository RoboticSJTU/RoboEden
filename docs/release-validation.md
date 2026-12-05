# Release candidate validation

These are bounded integration checks on a provisioned Linux GPU host. Native Codex
used its existing host login. Evidence comes from the evaluation host and action
ledger, not just the planner's final text. This is not a benchmark reproduction.

| Original scene | Official learned pack: completed camera motion (applied steps) | RoboEden-online: completed action |
|---|---|---|
| Workstation Desk | view_localized_target (52) | Authored and called a read-only skill reporting the current observation cameras |
| Cabinet & Drawers | view_localized_target (54) | observe_current |
| Cluttered Tabletop | view_localized_target (64) | observe_current |
| Kitchen Counter | view_localized_target (34) | observe_current |

All eight evaluation hosts closed with a report. Online checks used the starter
only, returned observations and applied zero motion steps. The tested tasks
were deliberately small; these checks do not establish grasp or full-task success.
Per-run evidence includes the action ledger, camera frames, applied-step counters
and the simulator video. These local outputs are intentionally not distributed.

| Check | Result and boundary |
|---|---|
| Custom base URL and local pack | A local mock Responses endpoint received the selected non-default model, image inputs and tools through the real Codex app-server. The real WS scene used a round-tripped pack in a different directory. No third-party provider or paid API was tested. |
| Offline handoffs | Recording and bundle gates, edited-receipt rejection, isolated provider lease, and separate task-to-graph workspace tested with short fixtures. No full capture, reconstruction or development campaign was run. |
| Symbolic replay | On an archived WS design, selected 57 of 64 directed arcs and verified all 16 goal witnesses against the compiled projected draft. No physical execution is implied. |
| Supervision | Bounded controller, supervisor, recovery and live working-edge tests; no multi-hour lead dispatch. |
| Simulation adapter (experimental) | SAPIEN block/table test: calibrated 1920×1080 wrist image, 2,026,384 valid depth pixels, 12 steps, measured 0.0250004 rad joint delta, verified reset. No second engine or real hardware was tested. |
| Fresh Git checkout | Verified four learned packs and the online starter, eight contract tests, and four original scene builds with mesh/URDF references resolved inside the checkout. No network download or clean driver installation implied. |
| Installation | Planning profile command plan, dependency discovery, pinned GraspGenX plus patch check and vendored VAMP verification. Not a clean GPU installation. |
| Studio | Chromium rendered both pages, settings and a real decision with both cameras; checked that the external-camera box is absent from wrist and returned images. A separate live CD001 online episode published the field frame, two planner inputs, an in-flight boxed action, and its two returned images in that order. This does not stand in for a live three-stage campaign. |

## Repeat short checks

The release and supervisor test selection passed 74 tests; the planner-feed checks add two more. In the configured main environment, from the checkout root:

```bash
python -m roboeden doctor
python -m pytest -q tests/test_release.py tests/test_planner_feed.py support/tests
python support/functions/bootstrap_sources.py --only graspgenx vamp --check
python -m roboeden.sim_smoke --output runs/local/verification/bridge-new.json
PYTHONPATH=. python tests/mock_responses_smoke.py
```

Use the [planning quick start](../README.md#start-with-planning) for a bounded
real policy call. The optional browser check takes a Chromium executable and
expects a local Studio with the CD001 learned smoke run (see the test's CLI
arguments). Run the full workflow only as a separately budgeted acceptance
campaign. Licensing, clean-host installation and independent end-to-end learning
remain publication/validation gates; see [NOTICES.md](../NOTICES.md).
