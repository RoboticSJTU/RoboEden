# Manipulation Worker: Judgment Guidance

- EEF pose sampling, batched IK, and trajectory tracking are useful techniques, not the only permitted construction. Choose the method that exposes task-relevant freedom and fits the complete interaction.
- Cheap filters help only when their rejection is meaningful. Low preference scores, preferred approach angles, and small top-k retention can hide feasible modes.
- On contact rejection, compare the designed geometry with the actual planner context. Repeating a search cannot correct duplicated attachments or a contact policy lost between helpers.
- Generalize from current geometry, not a successful coordinate or seed. Inspect execution and successor usability; a locally valid grasp may still be the wrong strategy.

## Track IK Direction

- Solve order need not match execution order. Prefer the more constrained endpoint to reject infeasible branches early; this is not a reverse-only rule.
- For grasp approach, reuse open-gripper grasp IK and track outward to pregrasp. For placement descent, solve the held-object contact pose and track outward to hover. Reverse the solved joint path for execution and connect transit to its actual solved endpoint.
- Preserve useful branches, fixed fingers, and relevant state/segment collision coverage. Placement contact allowances must not exempt the robot or carry into full-payload transit. Endpoint feasibility alone does not establish a usable path.
- Reverse the solve order, not the physical task. Keep execution events, attachment transitions, moving-geometry/time relationships, and force requirements correct; preserve protected return. Retreat/lift often already start at the constrained end. Use another direction or method when reversal does not fit.
