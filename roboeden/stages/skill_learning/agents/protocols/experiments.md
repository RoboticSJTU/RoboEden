# Experiments, State, and Evidence

Choose experiments that resolve consequential uncertainty or improve robot behavior. Reuse applicable evidence; after repair, repeat affected checks, not every level.

## Per-Task Development Order

1. **Define the current task.** Record its actual starting state and observable acceptance criteria. Break it into ordered physical steps. For each step, name the necessary input state, intended physical effect, and the state the next step needs. Keep this short in `work.md`; this is a development plan, not a reference sequence for the planner.
2. **Work on the earliest unverified step.** Reuse a skill when current evidence covers the mode, scene conditions, and successor state; otherwise validate the missing coverage, repair the skill, or develop it. For a new or changed capability, follow the levels below on the applicable step before advancing. Reuse verified prefixes and do not rerun unrelated checks. Diagnose the current blocker rather than developing downstream steps against a fabricated predecessor.
3. **Advance only from a verified successor.** Verify the observed effect after all motion, including the required return when applicable, and that the next step can actually start. Save the natural successor if it will be needed again. If progress requires an unresolved capability or environment change, keep the task open, report the exact blocker and next action, and do not move to the next task unless the user redirects.
4. **Verify the whole task.** Run a fresh, independent L5 from the declared task start with the selected product version. The product chooses actions and recovery from observations. Verify the final physical outcome against the task criteria and review how each action achieved its effect. If an action needed repeated retries to achieve its intended effect, record the eventual physical result as diagnostic evidence, not an L5 pass. Use the failed attempts to identify why the action was unreliable and repair the cause so it works consistently across relevant variations, not just on the successful attempt. Repeat the affected checks, then run a fresh L5. Only verified L5 completion closes the task and permits advancing the queue.

Open a baseline run when it will reveal a real gap; a baseline stop is a diagnostic, not proof of physical impossibility. A product action must earn its effect through its robot commands in the authorized environment. Do not create task progress by setting object poses, actuating environment joints directly, or editing the start state. Development-only offline diagnostics and checkpoint restoration do not count as progress.

## Development Progress Review

The Robotics Lead actively reviews every running or blocked task at the user cadence, with a ten-minute default. A process, GPU lease, heartbeat, new log, or rerun is operational activity. Count a new verified successor, accepted edge, or independent whole-task pass as progress. Record a diagnostic conclusion separately with the tested hypothesis and the observation that ruled it in or out. Reference the original receipt, independent assessment, or checkpoint. When there is no new evidence, identify the exact edge, phase, and dependency.

Investigate blockers during the review. Read the originating logs or observations and the verified inbound route. Check launch and queue health for infrastructure failures, controller receipts and idle ownership for interruptions, and source and target conditions for physical failures. Determine the earliest responsible step and reuse relevant edge experience. Try a scoped recovery or discriminating experiment immediately when safe. Examples include resuming at a verified checkpoint, repairing the responsible skill, requesting grounded graph revision, or assigning eligible independent work while the affected task stays open. An unknown execution outcome must be resolved before any further motion in that run.

Record the attempted recovery, its observed result, and the next evidence-bearing action in `work.md` or the campaign review. A recommendation, a model decision, or a successful restart leaves the incident open until a new checkpoint, trial, or other direct evidence confirms the expected recovery. Keep unrelated work running within the authorized capacity and report external dependencies with the evidence and owner.

Before replacing work on a blocked task, review any proposed route to that same terminal. Default to trying a suitable untried alternate from a verified predecessor. If the decomposition needs revision, send the task back with the other tasks' decompositions and current development results. Preserve affected tasks' verified prefixes and original terminals. Validate the changed suffix, refresh the development order, and give the revised route first use of the original seat when it is next free. While a review, revision, or ranking is pending, launch eligible independent work using the current heuristic.

After each independently reviewed execution, assess the task's feasibility from the observed result, earlier attempts, and remaining experiments. Record the observed blocker and preserve original images, controller receipts, and source checks. Ask for a human hint when a concrete answer could change the next route or establish a missing fact. Continue independent experiments while the request is open and use the answer when it arrives. If the human confirms the task is infeasible, finish any in-flight controller command safely, stop developing that task, keep its verified skill and attempt evidence, and recalculate the remaining development order.

## Levels and Progression

| Level | Evidence |
|---|---|
| L1 Perception | Task-useful geometry from current public observations |
| L2 Planning | Complete connected primary trajectory with relevant feasibility checks |
| L3 Recorded-input planning | Planning transfer using original reconstruction evidence; no execution |
| L4 Single skill | Actual execution, physical effect, and usable successor state |
| L5 Autonomous task | Product planner independently chooses actions and recovery |

For each new or changed step, establish L1, then L2, applicable L3, and L4 before advancing. L5 follows the verified chain and verifies the task as a whole. Skip L3 only when no useful recorded evidence exists and record why. Reuse applicable evidence at every level; neither offline planning nor a diagnostic run is L4 execution evidence. Historical level labels retain their original meaning.

## L3 Recorded-Input Planning

**New design, new original-scene check.** After every algorithm redesign, rerun the affected modes on applicable original-scene recorded inputs with the new code. A previous pass, a unit test, or success in a variant does not validate transfer. Check each changed direction from an appropriate state; record the version, frames, outcomes and any untested scope. Reuse unaffected evidence.

The skill owner inspects `recording/manifest.json` after L2, before L4. Use the [video toolkit](../../seed/video_validation/README.md) to select at most four visually reviewed, meaningfully different frames, covering the intended action modes and relevant variation rather than adjacent duplicates. Opening checks do not cover closing.

- **Direct evidence:** use synchronized recorded RGB-D, calibration and measured robot state to attempt the complete primary plan.
- **Partial evidence:** supplement missing prerequisites with applicable, provenance-backed L2 planning data or earlier observations; test the parts supported by the recording. For example, combine recorded placement-space geometry with an L2 object/grasp estimate. Label supplemented inputs and tested/untested scope; do not claim the recording proves holding, contact, or full-task success.
- **No usable evidence:** record why and skip L3. Missing one prerequisite is not grounds to discard otherwise useful partial evidence.

Keep source versions, phase semantics and relevant collision coverage. Resolve coordinate frames and compatibility explicitly; never invent successful predecessors, closed references or object truth. Do not execute motion or restore a simulator from recorded frames. Record frame selection, input provenance, outcomes and limits. Lead carries this action-mode coverage into the L4/L5 handoff; partial evidence is not a full pass. See the toolkit for input preparation; video-only checks do not prove unseen shape/placement robustness.

## Scene and Reusable Starting States

Use authorized scene runtime/resources/physics unchanged. Save actual parent and successor states; retry world-changing failures from that step's parent, not a reset/replayed prefix. Retain useful perception and state provenance. Restore only at safe boundaries, end clients first, then reconnect and refresh observations/caches. Use the [checkpoint interface](../../../../../runtime/libraries/runtime/docs/checkpoints.md); RGB-D is not a checkpoint. Unsupported restoration needs explicit Platform repair, not a claim of equivalent state.

Full-task L5 uses the declared task initial state under the selected versions, one product conversation/skill context/session per evaluation, and a fresh evaluation after repair. A verified natural intermediate state can support a diagnostic or a task explicitly defined to start there; it cannot establish full completion from an earlier start. No developer action sequence, ground truth, checkpoint controls, or out-of-band state changes enter the run after it starts.

## Failure and Recovery

For a [task-relevant model repair](../design.md#1-trajectory-first-robot-development), leave the Reconstruction delivery and recording untouched. Copy the selected scene bundle under `<campaign_dir>/`, repair only the affected geometry and refresh its bundle metadata and integrity hashes. Bind the run-local config and a fresh host to that copy; never restore a pre-repair physics checkpoint into it. Recheck the affected interaction, then resume the task. In `work.md`, record the evidence, original and repaired versions, and what the recheck showed; attribute subsequent results to the repaired scene.

Inspect representative geometry/rejections or motion evidence; choose a comparison that distinguishes causes. Offline collision-disabled diagnostics are not executable validated paths. Repair the responsible skill, observation or planner layer without hiding defects in prompts, weakening safety, or repeating uninformed retries. Preserve functional tolerance and useful successor states. Prioritize the current task; pause conflicting work, not independent useful work. Known affected regressions must be resolved before declaring a repair ready.

## Performance Optimization

Make the task work first. After success, the Lead assigns optimizer responsibility for any skill call exceeding **30 s non-execution wall time**; earlier optimization is appropriate for a blocking bottleneck or user request. Measure full skill-call time minus primary and protected-return execution/rendering, including perception, all search/retries, return preparation, IPC and output. Planner decision time is separate. Missing boundaries mean unknown or a labeled conservative bound, never an assumed pass.

This is not a cancellation timer or first-success gate. Preserve useful capability and protected return; retain over-budget attempts and unresolved performance limits. Apply the [optimizer's rules](../roles/action_skill_team/performance_optimizer.md).

## Access and Ownership

The [allowlist](../config.toml) is a behavioral ceiling, not a sandbox or edit ownership. Read current campaign material and required resolved runtime dependencies only; historical campaigns/chats/backups/Git history require user authorization. Current HEAD/status/diff and necessary current-service metadata are allowed.

Assign one editor per file and one online caller; obey configured agent/GPU limits across nested work. Offline GPU use still needs the lease; unknown device use counts as GPU work. Record ownership/release in `work.md`; never stop shared or others' processes. Handoffs state goal, parent, versions, findings, unresolved scope and ownership, not entire histories.

## Evidence and Results

Reference original inputs, versions, parent/end states, timings, failures and effects; do not create a duplicate event store. Review relevant [primary/return motion clips](../../../../../runtime/libraries/runtime/README.md#immediate-action-video-review), not just endpoint images. Distinguish plans, execution, physical effect and autonomous completion; disclose missing evidence. Reports include every attempted call under the [timing rules](../roles/report_editor.md#per-step-timing), without nested-timer double counting. Use concise chat for routine updates; milestone reports do not stop the host or add approval gates.
