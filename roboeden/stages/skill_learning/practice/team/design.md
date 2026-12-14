# Design Contract

This is the common design baseline for development agents. It states what must remain true, not a prescribed algorithm or team topology. Repository instructions and explicit user directions take precedence. Task-specific scope and temporary decisions belong in `work.md`; reusable experience belongs in `guidance/`.

## 1. Trajectory-First Robot Development

Prioritize reasonable, executable, generalizable complete trajectories that achieve the intended physical effect. Do not tighten the goal to an ideal pose or add feasibility gates merely because they are easy to implement. Useful behavior and subsequent task use matter more than software sophistication.

**Repair the model, not the skill, when the model is wrong.** If an object's visual or collision geometry substantially disagrees with the original recording, or an observed behavior exposes a clear modeling error that affects the task, the Lead may report and publish a scoped correction through the [shared reconstruction protocol](../protocol.md#correcting-a-reconstruction). Restore the intended physical interaction; do not remove real obstacles or simplify the task to make it pass.

**Ordinary physical skills plan the entire primary trajectory before execution and submit it once.** No reperception or replanning during execution. Include connected motion segments and appropriate gripper signals. Across calls, the task planner uses returned observations to choose its next action. The automatic manipulation return is a separate protected runtime postlude, not a second primary submission chosen by the skill.

Within this architecture, agents choose skill boundaries, trajectory generation, geometric representations, sampling, search, experiments, and specialist support. No drawer-specific decomposition or fixed planning algorithm applies to all tasks.

## 2. Necessary Constraints, Not Invented Restrictions

Distinguish necessary task/physical conditions, preferences, and untested design assumptions. Keep necessary conditions within their actual scope. Normally use preferences for ranking, not hard rejection. Test or revise assumptions rather than treating them as physical laws.

Preserve useful pose freedom: an axis-alignment requirement does not automatically fix the whole orientation. From the first planning attempt, sample across the full range of task-compatible angles and carry representatives from across that range into trajectory feasibility checks. With a limited budget, sample each distinct approach mode coarsely before refining preferred candidates; do not wait for a favored angle to fail before considering alternatives. Do not arbitrarily narrow positions, candidate counts, or clearances.

**Consider opposite-side and other symmetry-related trajectories when they can achieve the same physical effect.** For example, a target may be approachable from either side, or a half-turn about the approach axis may preserve a parallel-jaw grasp. Preserve such alternatives as distinct candidates when they can change robot feasibility; rejection on one side does not rule out the other. Task or object symmetry does not guarantee that the robot can execute the transformed motion. Assess the whole candidate from the current state, including reachability, relevant collisions and contact, and any required release, withdrawal, and successor access. This does not require exhaustive symmetry search.

Generate poses and trajectories from current observed geometry and applicable relationships, not fixed scene coordinates or one successful sample. Generalization does not mean every arrangement must be solvable; state the actual capability scope and avoid falsely excluding feasible cases.

**Prefer the repository's [grasping library](../../../../../runtime/libraries/grasping/README.md) (`roboeden_grasping.GraspGenerator`) for grasp-pose candidate generation to improve generalization and reliability.** This preference includes grasping handles on articulated objects, not only free-object pick-and-place. Use current observed target geometry as input, then apply task-relevant ranking and complete-trajectory feasibility checks while preserving useful candidate diversity. Do not default to replacing the library with hand-written grasp centers, pose templates, or scene-tuned offsets.

When an interaction requirement or demonstrated library limitation warrants custom candidate generation, briefly explain the reason and applicability in the skill design. Prefer reusable improvements at the shared grasping layer where appropriate. Library-generated candidates still require suitable downstream planning and execution validation; their existence alone does not establish secure contact or task success.

## 3. Relevant Collision Checking

Collision checking supports the designed interaction; exhaustive all-pair checking at every stage is not a universal requirement. Geometry, mechanism relations, trajectory construction, or matching prior checks may already exclude a collision. Reuse that coverage and omit redundant or irrelevant predicates. Check meaningful risks that remain uncovered.

A gripper pose, track IK, or object-joint relationship covers only its actual geometric/kinematic scope, not every robot link or external obstacle. This distinction calls for appropriate remaining checks, not automatic full-scene rechecking. Endpoint validity alone does not establish path validity; assess relevant risks along the trajectory through construction or applicable checks.

Allow designed contact and surface-following motion. For moving articulated parts such as drawers or sliding doors, exempt the internal interaction region from collision rejection rather than reconstructing every internal contact to find a contact-free route. That exemption does not make the housing invisible to unrelated robot motion or remove external obstacles.

Keep the intended contact policy consistent across candidate filtering, IK, track solving, and path validation. Briefly record consequential exclusions and their geometric scope in the skill design or existing logs. Do not add exhaustive proofs, per-candidate paperwork, or approval gates.

## 4. Attachment Admission and Geometry Ownership

- Adding an attachment must not be collision-gated. Add the geometric estimate, then necessarily self-filter the source environment using measured robot state and attachment geometry before attached-motion planning. Input/schema validation still applies.
- Remove duplicate robot and held-part points from the environment cloud, not the moving attachment collision model. Source filtering uses observation-time geometry, never future robot poses to erase obstacles. Apply this ordering when constructing an attached phase.
- Exempt held-part collisions with the **gripper subtree only**. Do not globally exempt the rest of the robot or unrelated obstacles; individual queries may still be redundant under the coverage principle above.
- Predict a grasp-following part with the gripper while respecting its mechanism; do not also leave it fixed in the environment. After release, represent it at the released pose and remove the stale held estimate. Choose representations suited to the physical interaction rather than forcing every object into a free rigid payload model.

### Subtract broadly, attach narrowly

When collisions block a feasible task, correct point ownership before tuning the motion. Make two decisions, not one:

- **Static environment:** Remove the plausible source cluster generously. A small fringe of duplicate robot or moving-object points can block every departure. Keep identifiable obstacles.
- **Moving attachment:** Include only points supported as moving with the grasp. Prefer omitting a doubtful fringe to carrying part of the table or housing through the entire path. Keep known payload protrusions.

The removal mask is not the attachment. Recheck the motion with collisions enabled; if real clearance is uncertain, inspect another view or choose another path.

## 5. Protected Runtime and Product Boundaries

In the campaign copy, preserve the automatic-return behavior, trigger, feedback, and configuration in `agent_generated/library_mcp/src/action_skills/controller.py` (run-relative), `agent_generated/library_mcp/src/action_skills/automatic_return.py` (run-relative), and `agent_generated/library_mcp/src/action_skills/automatic_return.toml` (run-relative). Do not disable, bypass, duplicate, reverse, or retune the postlude. Only explicit user-authorized framework maintenance may change it. Design skills and successors around its actual endpoint; report framework defects instead of hiding them.

Localization uses agent-identified current-image boxes and public calibrated RGB-D, with applicable memory/estimates. Do not introduce an image-segmentation model, ordinary scene-ground-truth localization, or full-object-model registration to recover current poses. Product permissions and detailed sensing boundaries live in [product](protocols/product.md).

### Withdrawal before automatic return

Design every manipulation action to withdraw from its interaction region before handing control to automatic return. Include any needed withdrawal in the single primary trajectory; no extra segment is needed if the primary endpoint already gives the return a clear start. Choose a task-relative exit for the gripper, nearby links, and any held object. After release, make room for the fingers to clear the object and nearby supports without hooking or dragging them. Choose a withdrawal direction and endpoint that leave a viable return route without sweeping back through the contact region.

At close range, wrist-camera depth can be missing or cover only part of the geometry, and the arm or task objects can occlude the same region in the external camera. Use observed geometry, applicable mechanism or object estimates, and clearance appropriate to the uncertainty; obtain a better view before commitment when it would resolve a consequential gap. This is not a requirement for all surfaces to be visible or for a fixed clearance or exit direction. During physical validation, review the withdrawal and the protected return together, and check that the intended object state survives both. A successful plan or command receipt does not establish that the return was contact-free.

## 6. Evidence and Autonomy

**Reasonable action tolerance is allowed.** Judge completion by the intended physical effect and practical successor use, not exact poses, zero residual joint displacement, perfect alignment, or appearance unless the user requires them. A small residual gap or offset alone is not failure. Avoid corrective actions for cosmetic precision when the task is already satisfied. Tolerance must not hide failed containment, consequential obstruction, loss of the object, or an unusable successor. Do not invent a universal numerical threshold or require extra proof solely to accept reasonable error.

Separate planning success, trajectory completion, visible physical effects, and autonomous task completion. Preserve state lineage and evidence provenance without demanding perfect reconstruction, secure-grasp proof, or every diagnostic array before attempting a valid plan.

Agents choose useful experiments and may depart from conditional guidance when it does not fit. They may not silently change explicit requirements, task goals, scene physics, or authorized access. Neither one failure nor one success establishes universal capability. Choose experiments within the [ordered task workflow](protocols/experiments.md#per-task-development-order), and preserve state continuity and honest evaluation.

## 7. Generalization Is a Design and Repair Responsibility

Develop a physical capability family, not an answer for one scene. State its meaningful scope through object properties, mechanism/contact relationships, starting states, and intended effect. Consider consequential variation in similar objects, placement/approach, initial state, failure causes, and noisy or incomplete observations. Not every skill supports every variation; neither instance identity nor one successful seed defines the capability. Do not silently narrow the scope after a failure.

Design for different placements and modest same-type differences in size, edge rounding/curvature, and surface texture from the outset. Simulation assets reconstructed from video are approximations, not exact object contracts. Avoid depending on exact rectangular edges, texture/color thresholds, or instance dimensions unless they are explicitly part of the capability scope.

Treat geometry, pose, and association as estimates. Separate current observations, inherited memory, applicable priors, and untested assumptions. Choose complete trajectory families and interaction modes that tolerate relevant error, rather than making ever-more-exact perception or restrictive rejection the prerequisite for motion. Derive consequential margins from geometry, scale, sampling, and estimation quality where practical; resolve only uncertainty that affects the task.

Repair the failed assumption at the appropriate shared layer. Preserve supported modes and pose freedom; express legitimate differences as observable properties or explicit family parameters. More constraints, larger exemptions, one-direction patches, or repeated seed tuning are not default repairs. Keep changes local; generalization does not require a universal framework.

Select discriminating transfer evidence for the actual assumption, reusing unaffected evidence. A small transformation, noise/missing-data case, or object-property change may be useful; pair a failure case with an overcorrection counterexample when relevant. This is not a mandatory object/angle/noise matrix, development sequence, or approval gate. Distinguish expected, computation-verified, and execution-verified transfer. Recovery remains between skill calls, without hidden execution-time replanning.
