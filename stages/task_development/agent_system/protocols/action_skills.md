# Action Skill Protocol

Use the [design contract](../design.md) for trajectory architecture, candidate freedom, contact policy, and attachment handling. This protocol defines interfaces and state semantics, not a fixed algorithmic pipeline.

## Skill Design and Completion Criteria

Describe the physical intent, applicable object/interaction family, starting states, end state, subsequent use, and consequential variation in an existing design note or interface description. Apply the [generalization responsibility](../design.md#7-generalization-is-a-design-and-repair-responsibility) and [action tolerance](../design.md#6-evidence-and-autonomy); no new template or approval step is required. Leave reasonable margin without turning ideal precision into an acceptance gate. Accept deviations that satisfy semantics and do not obstruct subsequent execution. A trajectory ending is not proof that the object moved as intended.

Choose a representation and trajectory family appropriate to the task. Use shared computation where useful; do not require a general framework before the first experiment. A necessary geometric constraint should follow the interaction, not an arbitrary preferred grasp angle or a past successful scene.

After task success, apply the [30 s non-execution budget and optimization trigger](experiments.md#performance-optimization). This does not delay initial task completion or permit removing useful capability.

## Skill Scope

The team lead and owner choose reuse, internal variants, new interfaces, merging, or explicit retirement. Reuse applicable evidence and implementations. Create a separate public skill when the planner benefits from a meaningful distinction in intent or applicability, not automatically for every algorithm/configuration change. Share internals without erasing useful choices.

Keep observation-motion actions distinct from manipulation; the product decides when observation is useful. Skill descriptions explain semantics, scope, tolerances, subsequent conditions, and completion meaning. Parameters match actual code. See current [manipulation](../../agent_generated/library_mcp/src/action_skills/manipulation/README.md) and [observation](../../agent_generated/library_mcp/src/action_skills/active_perception/README.md) capabilities, not assumed universal support.

## Parameter Design

Expose only necessary task semantics and image hints under [product boundaries](product.md). Compute poses from observations and relationships. Keep execution tuning in developer config/profiles; do not hardcode scene poses or ask the planner to tune a failing solver. Preserve other skills' contracts when changing shared configuration.

## Execution Memory for Symmetric Actions

Successful trajectories may support reuse or reverse replay; this is an option, not a required strategy. Distinguish submitted commands from measured motion. Check current target/state, connection, and relevant environment changes; handle contact, gripper signals, release, and retreat semantically rather than blindly reversing commands. Never reverse the protected automatic-return postlude.

Keep memory internal and versioned with saved states. Memory enrichment must not change physical state and is not a new physical action. A held estimate is neither a secure-grasp certificate nor permission to ignore external geometry. For an existing held-object memory, propagate the grasp-time depth cluster and attachment with the measured gripper pose when current held depth is missing or ambiguous. Do not make reacquisition a universal placement prerequisite or restrict this inheritance to one destination type. Report estimated provenance; do not claim secure holding. Release, reset, and explicit discard invalidate reuse; absent memory is a different condition from absent current depth. Correcting an estimate does not physically release an object.

## Actionable Outcome Feedback

Distinguish observed task effect from command completion and geometry estimates. Where evidence supports it, distinguish inadequate observation, ambiguous association, search exhaustion, actual physical limitation, partial effect, changed state, and unknown command outcome. Search exhaustion is not proof of physical impossibility; unavailable current depth is not proof of missing held geometry. Report the useful distinction without inventing certainty or exposing privileged internals. Let the planner choose an informative subsequent action rather than prescribing identical retries. Evaluate tolerated residual error under the task semantics, not an ideal target pose.

## Shared Implementation Conventions

Use the [code layers](../../agent_generated/DEVELOPMENT.md) and [controller interface](../../agent_generated/library_mcp/docs/development.md). Ordinary robot communication uses cached observations and whole-trajectory execution; native simulator access/diagnostics stay host-private. Depend on packages and shared `agent_generated` modules, not MCP-server implementations.

Compute all primary segments, their connections, predicted geometry, and gripper commands before one submission. Start from current measured state; subsequent planned segments use their predicted predecessor state. Perception, candidate generation, ranking, IK, and planning can be organized as appropriate; their documentation order is not a mandatory development workflow. Necessary feasibility checks follow the designed contact policy, not a default all-pair checklist.

Manipulation automatically returns after confirmed primary execution completion, including when its task effect is uncertain. Camera-motion actions do not trigger it. The return preserves configured behavior for empty/estimated-held geometry; incomplete return is reported as partial. Design around this actual endpoint and the protected files in [design.md](../design.md#5-protected-runtime-and-product-boundaries). Do not modify, disable, bypass, duplicate, or retune the mechanism.

Include any needed [withdrawal before automatic return](../design.md#withdrawal-before-automatic-return) in the primary manipulation trajectory. Check the physical outcome after the protected return as well as at the end of the primary action, especially where wrist depth is incomplete and the external view is occluded.

Do not add full-surface reconstruction, settling, support proof, held-object confirmation, or exhaustive unknown-space proof as universal execution prerequisites. Diagnose the actual task-relevant limitation when information is insufficient.

## Planner Experience Maintenance

In the current campaign copy, maintain [planner experience](../../agent_generated/task_planner/experience.md) as concise reusable per-skill usage lessons. Skill owners and the Planner Engineer contribute; the team lead names one editor and transfers ownership explicitly. Record actionable box-selection experience as part of skill development: which object/part/support region to cover, what must remain included, useful views, and how to resolve observed ambiguity. Keep lessons transferable; no fixed pixels, scene-specific action sequences, or prompt workarounds for geometry defects. Update invalidated lessons. Do not include development diaries, task answers, privileged scene poses, or duplicate tool descriptions.
