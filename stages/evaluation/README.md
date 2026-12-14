# Reproducing a planning comparison

The release supports a paired simulation comparison on four original scenes.
Each scene has five task instructions. A complete sweep runs the same 20
instructions with the two methods, for 40 episodes per repeat. This scope
does not include every variation, baseline or hardware trial in the
[paper](https://arxiv.org/abs/2612.08837). The supplied packs let you evaluate
planning without repeating offline skill learning.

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
task="$(sed -n '3p' simulation_human/scenes_new/complex_workstation_v1/test_tasks.txt)"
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
