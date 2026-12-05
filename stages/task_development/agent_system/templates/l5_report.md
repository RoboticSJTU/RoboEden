# L5 Human-Review Report Template

Use this template whenever delivering an L5 human-review report. The annotated full-run video is a required deliverable, not a highlight reel or a link to an unannotated recording. This is a reporting requirement, not a new validation or approval gate. Use existing evidence offline; do not rerun the task, move the robot, or stop a live host to make the report.

## Report Layout

1. **Task and outcome.** State the instruction, run and versions, starting state, verified physical result and evidence cutoff. Separate the planner's conclusion from the verified result.
2. **Full run (`#full-run`).** Near the top, embed a playable annotated MP4 for the actual L5 run supporting each task outcome presented. Cover the actual stop as well as success. Keep runs separate; never splice successful segments from retries into one run. Link the annotated MP4 directly and retain a way to inspect the original motion evidence.
3. **Action index and timings.** For each attempted call, provide its position in the replay and two jumps: the start of its decision interval and the moment the call and its annotations appear. Use a call jump even when that action emitted no box. Include the [per-step timing table](../roles/report_editor.md#per-step-timing) and unit/boundary definitions.
4. **Outcome evidence and limits.** Explain what the run demonstrates and which observations support or limit the result. List incomplete attempts and describe any evidence gaps. Supplemental clips may illustrate contact or failure, but do not replace the full run.

## Full-Run Video Layout

Use a landscape split screen. Keep information readable at normal report width; annotate the video itself so the direct MP4 remains intelligible outside the page.

| Region | Required content |
|---|---|
| Header | Task, run identifier, and replay context |
| Left: execution | Main external or evaluation view, plus a synchronized wrist view when recorded. Label the views; an evaluation camera is not planner input. |
| Left: current phase | Indicate input preparation, planner decision, skill processing/planning, primary motion, protected return, or final assessment as evidenced. Show the call's decision interval and primary/return planning times separately; label unknowns. |
| Right: planner output | Call number, readable action title, exact tool name, and actual task-relevant arguments (such as target, destination or direction), camera IDs, and normalized box coordinates. Show the output from the recorded dispatch point, not before. Label tool receipts separately from planner output and physical success. |
| Right: decision image | Show the archived input image for each boxed camera, with a high-contrast rectangle at the planner's actual box. Label target versus destination and include a contextual magnifier for small boxes. If a call uses multiple views or box types, show all logged boxes on their respective images with distinct labels. |
| Opening and ending | Show the task instruction and initial observation context. Show the logged final status and reason at the end, distinguishing planner judgment from a host stop/error. Label any held end card or retrospective display so it is not mistaken for measured run time. |

Use the **decision input as a freeze-frame** while execution continues on the left. Boxes are the planner's selected regions, not a tracker, a segmentation mask, or an editorial correction. Do not project them onto later motion frames or onto another camera. Scale the logged coordinates against the exact source image, including any crops or padding used for display. A call with no box should say so; if the input/box pairing cannot be verified, show the logged arguments and mark the overlay unavailable rather than guessing.

## Assemble from Original Evidence

- Read the [planner records](../../agent_generated/task_planner/README.md#records): initial instruction and camera images from `input.json` / `initial/`, call starts and IDs from `events.jsonl`, call arguments and receipts from the events and `actions.json`, and camera-labeled images from `images/`. Pair hints with the planner-visible image for that decision, normally the initial input or the most recent returned image for that camera. Include dispatched calls without receipts, labeled as outcome unknown unless there is separate verified evidence. Use `result.json` for the actual conclusion and its source, not hidden reasoning or inferred intent.
- Match calls to their host evidence and use the [finalized trajectory manifests](../../../../libraries/runtime/README.md#immediate-action-video-review) for motion and camera alignment. Include primary motion, protected returns, observation moves, and recorded recovery motion in order. Include decisions, waits, failed calls without motion, and the final assessment. Still images are not motion video.
- Reconstruct the observed run wall clock from stored timestamps and keep waits in the playback (hold the most recent observed frame when no new frame exists). Explain that this is a reconstruction, document timeline alignment/interpolation, and label missing/estimated intervals instead of fabricating movement or precise timestamps. Do not silently trim waits, failures, or returns. Distinguish a recorded interval with no motion from an interval with missing footage.
- If evidence is incomplete, embed the longest honest reconstruction, mark gaps on the replay and in its caption, and state which full-video requirements could not be verified. If no playable reconstruction is possible, report the required video as missing; do not present a substitute as complete.

## Before Delivery

- Reconcile the replay and index against every dispatched call and the actual terminal event. Check both jump types, box placement and source camera for each annotated call, readable text/magnifiers, and primary/return coverage. Keep the original durations and decision-wall proxy semantics in the timing table.
- Open the report in a browser and verify the embedded video, annotations, seeking, and evidence links. Preserve final assets, original evidence, and minimal reproduction information; write only in the assigned report directory.
