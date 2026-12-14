# 04 · Deployment

Run an unseen instruction with the [planning CLI or Studio](../../../README.md#quickstart).
The [job coordinator](../../cli/plan.py) selects a [pack](../../../runtime/packs/README.md)
and starts a [trusted host](host.py) and the [planner launcher](../../../runtime/libraries/runtime/src/roboeden_runtime/hosting/planner.py).
The host snapshots the selected product and owns the original scene. The planner
uses public camera inputs, task text and feedback from admitted actions.

| Method | CLI | Starting point |
|---|---|---|
| RoboEden (RoboEden-full in website comparisons) | `--method learned` | A verified scene pack or a compatible `--pack` |
| RoboEden-online | `--method online` | The shared starter with examples and tools, without the offline scene pack |

During execution the planner can request a focused view, retry or choose a
different skill. Online authoring in the starter can supply missing skills.
The optional host repair agent has a separate `--online-skill-repair` setting.
The standard `roboeden plan` command does not turn on that host option.
A changed plan and a revised skill policy are distinct events.

For [Section III-C](https://arxiv.org/html/2612.08837v1), record the selected
method, pack digest, adaptation settings and observations. Use the
[evaluation protocol](../../evaluation/README.md) for outcomes, time and usage.

## Deploy a local pack

Use the ID from your [offline run](../../../README.md#offline-learning-pipeline).
For example, after `cabinet-learning` finishes, select its exported directory
under **Pack source** in Studio or run this command.

```bash
roboeden plan --scene cd001 --pack runs/studio/cabinet-learning/pack \
  --task "Open the lower drawer."
```

Only use packs from trusted sources. The host checks the scene, robot and file
digests in `manifest.json` and snapshots `product/` for the run.
See the [pack layout](../../../runtime/packs/README.md) for the contents.
