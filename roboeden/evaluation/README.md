# Evaluation

The release supports a paired simulation comparison on four original scenes.
Each scene has five task instructions. A complete sweep runs the same 20
instructions with the two methods, for 40 episodes per repeat. This scope
does not include every variation, baseline or hardware trial in the
[paper](https://arxiv.org/abs/2612.08837). The supplied packs let you evaluate
planning without repeating offline skill learning.

## Experiment scope

| Protocol | Tasks | Scene settings | Episodes per method and repeat |
|---|---|---|---|
| [Public comparison](../../README.md#scenes-and-tasks) | 5 per scene, 20 total | Original scenes | 20 |
| [Paper, Section IV-A](https://arxiv.org/html/2612.08837v1) | 9 per scene, 36 total | Original plus placement, appearance and shape variants | 144 |

Use the scene IDs to map Fig. 3 to the public inputs. The figure order is
(a) `ts001`, (b) `cd001`, (c) `ws001`, (d) `dw001`. The public examples do not
supply the full variant matrix, external baselines or real-robot trials.

In the paper, the estimated minimum action count determines the thinking
budget. Short tasks (up to 5 actions) get 5 minutes, medium tasks (6–15)
get 10 minutes and long tasks (16–24) get 15 minutes. The public CLI
`--seconds` flag limits planner wall time. It cannot enforce the paper's
thinking budget on its own.

## Metrics and evidence

- **Table I** counts learned skills and weighted tokens spent on offline
  practice, excluding reconstruction. Keep these separate from online costs.
- **Fig. 5** reports success over scheduled trials. Aggregate thinking time
  and weighted token cost over successful trials only. Record the model,
  token weights, exclusions and sample count. Raw token totals alone cannot
  reproduce the weighted comparison.
- **Fig. 6** follows graph edits during practice. Keep revision history and
  distinguish action categories from executions and retries.
- [Timing](system_timing.py) and [planner retry adjustments](planner_timing.py)
  describe observed intervals. The [report writer](report.py) keeps planner
  judgement separate from independent success grading.

## Prepare the comparison

1. Record the Git revision, hardware, driver, Python and package versions.
   Follow the [quickstart](../../README.md#quickstart) through backend setup.
   Real episodes can incur service charges.
2. Use the same backend, model, effort, robot, deadline, repeat count and
   evaluation criteria for both methods.
3. Use the [scene and task list](../../README.md#scenes-and-tasks).
   Identify each task by scene ID and one-based line number.

## Run one pair

For example, use the third workstation instruction with a fresh episode for
each method. The learned method uses the matching scene pack. Online uses the
shared starter with no scene-specific pack. The host passes only the task text
and public observations to the planner.

```bash
task="$(sed -n '3p' roboeden/simulation/scenes/ws001/test_tasks.txt)"
roboeden plan --scene ws001 --method learned --task "$task" --seconds 900 --id trial01-ws001-03-learned
roboeden plan --scene ws001 --method online  --task "$task" --seconds 900 --id trial01-ws001-03-online
```

The 900-second limit is an example. For a full sweep, use the same
procedure with the corresponding scene ID and line number for each task.
Run one episode at a time. Keep both members of each pair, including failures.
Counterbalance the order across repeats to reduce service and warm-up effects.
Never reuse a run ID. Changes to a model service and stochastic planning can
change results even when the source and prompts match.

## Review the outcome

The trusted host loads a scene, validates the selected pack and starts a fresh
episode. The planner can access public observations and the run's skill tools.
Keep the simulator state, evaluator cameras and source scene files on the host.

For an episode named `ID`, inspect `runs/studio/ID/status.json` for the scene,
method, task and pack digest. In `runs/evaluation/ID/`, use the following files.

| File | Meaning |
|---|---|
| `task/result.json` | Planner judgement |
| `report.json` | Host status, admitted calls, action receipts and timing |
| `report.html` | Operator review with video and final frames when available |
| `host/evidence/recording.mp4` | Recorded execution frames when video is enabled |

- Check the pack digest against the manifest. Review the action receipts
  and final scene independently of the planner's own completion judgement.
  An admitted action may fail before execution.
- Define each instruction's final-state criteria before grading. For example,
  a hanging headset must remain supported by the stand after release.
  For a multi-part task, check every requested condition in the final state.
- Record one row per attempt with the method, scene, task number, repeat,
  host status, planner status, independent outcome and failure reason. Keep
  missing evidence or interrupted execution visible as unresolved. Report
  confirmed successes over all scheduled attempts, with unresolved counts
  and any exclusions listed separately. Report results per scene and overall.
- Distinguish end-to-end episode time from action planning time and simulator
  time. Record model usage separately when available. State the timing
  boundaries, warm-up procedure and hardware for any performance comparison.

## Rebuild a pack

Use the [offline learning sequence](../../README.md#offline-learning-pipeline)
with the main, SAM3D and Blender profiles. Keep the original scene on the
trusted host. Start from a new capture, verify each handoff, and record
the exported manifest. Evaluate that artifact with `--pack` in a separate
comparison. Do not replace an official pack or pool custom and official
results under a single method label.
