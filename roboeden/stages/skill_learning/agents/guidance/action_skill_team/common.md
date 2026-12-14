# Skill-Team Design Experience

The [design contract](../../design.md) owns mandatory trajectory, collision, and attachment requirements. The lessons below help choose a method; they do not prescribe a pipeline or require rereading all guidance before every repair.

## Construct Useful Trajectory Families

When sampling repeatedly fails, ask whether the interaction really requires the imposed angle, axis, or position constraint. Preserve free directions and diverse modes; ranking often expresses a preference better than rejection. More samples of the same restricted region may add little value.

A grasp that looks good locally may leave no useful exit or successor state. Consider the complete interaction, including release and the existing automatic return. Distinct contact parts may need different strategies, but a parameter change need not become another public skill.

## Diagnose the Relevant Geometry

A start-collision rejection may be residual source robot/payload geometry, stale context, or actual obstruction. Inspect the call's geometry and state, not just whether a filtering helper exists. When a contact phase fails, check whether a generic predicate contradicts the intended interaction before shrinking motion steps or sampling indefinitely.

Ask what stayed fixed that should move, and what is moving that should stay fixed. [Subtract broadly, attach narrowly](../../design.md#subtract-broadly-attach-narrowly).

Mechanism relations and constructed paths can make checks redundant. Recognize their actual coverage rather than applying either blanket checking or blanket exemptions. Keep deliberate contact semantics consistent through all planning helpers.

Noisy/incomplete boxed depth may benefit from nearby observed geometry, association, or local outlier handling. Do not require every surface to be visible or mistake synthetic completion for observation. A different view can help; repairing computation may be cheaper than moving the camera.

**Grasp for the next interaction, not just the lift.** For assembly, hanging, unhooking, threading, or slotting, identify where the object must engage or disengage its counterpart. Prefer a stable grasp elsewhere so the fingers leave the mating surface, opening, or support point and its approach or exit path clear. For placement, work backward from how the object will be supported after release: keep it suitably oriented during transfer and leave the open fingers a way out. If placement fails, identify whether the object shifted in the grasp, the model blocked a real opening, or the approach or exit lacked clearance before expanding the search.

## Reuse What Was Learned

For symmetric actions, compatible execution memory may avoid rediscovering a path; contact/release semantics still matter. For uncertain held geometry, an observation that presents the object to a robot camera may be useful. Neither method is mandatory for every action.

When task effects are already adequate, continue. When failures stop teaching anything, reconsider the diagnosis or try a different robot strategy rather than endlessly refining one implementation. Share concise per-skill usage lessons with the planner-experience editor.

## Design for Transfer; Repair the Cause

Use the design contract's capability responsibility during initial design as well as repair. Ask which assumption would change with another similar object, placement, approach, error cause, or noisy/partial observation. Local frames and physical relationships often transfer better than world-axis thresholds or semantic-instance branches. Applicable priors remain useful when their source and scope are explicit.

A repair should address that mechanism, not erase the current symptom by tightening pose freedom, widening all contact exemptions, or requiring a favorable view. Select a cheap discriminating variation or negative control when it can expose the same error elsewhere; this is a reasoning aid, not a compulsory test matrix. Reuse grasp memory through occlusion rather than demanding fresh held depth by default. Stop refining cosmetic residuals once the intended effect and successor use are adequate.

After each redesign, [recheck affected modes on original-scene inputs](../../protocols/experiments.md#l3-recorded-input-planning).
