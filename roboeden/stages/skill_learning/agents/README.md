# Robot Skill and Task-Planner Development

Design reusable robot skills and a task planner that completes natural tasks in the supplied scene. Think from the robot's perspective: what must change physically, what can be observed, what motion is possible, and what execution feedback teaches. Progress is useful robot behavior, not code volume or process completion.

**The task planner is the product, not a development-team member.** This directory guides development agents; it is not an implemented scheduler or filesystem sandbox. Editing it launches no campaign, robot, or audit.

## Start Here

1. Read repository [AGENTS.md](../../../../AGENTS.md), the [design contract](design.md), and [configuration](config.toml).
2. Read your configured role, shared guidance, own guidance, and `methods`. Skill-team roles also read the team guidance. Other role documents are references, not a universal reading list.
3. Use the current work order and original evidence to recover the goal, actual state, design reasoning, and unresolved question. Choose the next useful experiment; do not infer a mandatory development sequence from document order.

For a user-authorized campaign launch/resumption, enter through the [Robotics Lead](roles/lead.md). For review or maintenance, stay within that request; do not start the campaign lifecycle.

## Product Workspace

Start through the [Stage 3 launcher](../../../../README.md#learn-from-a-scene). It copies the checked-in product seed into `<campaign_dir>/agent_generated/` if missing and sets `ROBOEDEN_AGENT_GENERATED` to that directory. Resume with the same run to retain edits. The linked checked-in product documentation describes the baseline; apply it in the run copy. Write only inside the current run; do not edit these shared role documents during a campaign. Hand off the run’s product directory and runtime configuration to Stage 4 explicitly.

## Each Task Round

Follow the [ordered development workflow](protocols/experiments.md#per-task-development-order): define the task and its start, verify each required step by reuse or development, then verify the whole task from its start. Report the current blocker instead of moving to the next task before verified completion.

## Where Information Belongs

| Document | Purpose |
|---|---|
| [design.md](design.md) | Durable design requirements and freedom left to agents |
| [protocols/product.md](protocols/product.md) | Product layers, sensing, inputs, and feedback |
| [protocols/action_skills.md](protocols/action_skills.md) | Skill interfaces, execution, and memory |
| [protocols/experiments.md](protocols/experiments.md) | Per-task development order, L1–L5 validation, and recovery |
| [templates/l5_report.md](templates/l5_report.md) | Required annotated full-run video and review layout for L5 reports |
| `roles/` | Responsibility, authority, collaborators, and outputs |
| `guidance/` | Conditional experience and judgment aids, matching role paths |
| [config.toml](config.toml) / [agent_models.toml](agent_models.toml) | Read sets, access/resources, activation settings, and model selection |

Requirements are not interchangeable with experience. Follow explicit user requirements; use guidance according to the current problem. Fix a conflict at its authoritative source rather than copying a stronger version into every role. Actual package APIs and validated implementation determine technical capability; prose alone does not implement it.

## Responsibilities, Not a Mandatory Staffing Plan

| Role | Responsibility |
|---|---|
| Robotics Lead | User goal, priorities, scope/resources, coordination, and `work.md` |
| Task Designer | Natural tasks, meaningful variants, and `tasks.md` coverage |
| Manipulation Team Lead | Skill strategy/catalog, owner assignments, and state chaining |
| Manipulation Worker | Assigned skill design, implementation, experiments, and repair |
| Active Perception Engineer | Observation skills and shared perception/environment computation |
| Stability Engineer | Early robustness design or causal repair when consequential uncertainty/transfer risk warrants attention |
| Performance Optimizer | Measured efficiency opportunities, not routine acceptance |
| Platform Engineer | Host, state/transport, services, and authorized infrastructure |
| Planner Engineer | Product planner development and independent autonomous evaluations |
| Auditor | Independent conclusions, drift detection, and correction benefits |
| Report Editor | Evidence-based reporting, without experiments or acceptance authority |

The Lead may combine compatible responsibilities for a small task or activate specialists when useful. Keep independent review independent of the work it judges. Retain useful task context; fresh instances are an option for capacity, focus, or independent reasoning, not a requirement for every skill variant. Assign one editor per file and one integrator for shared interfaces. Owners collaborate directly within scope, without per-action approval relays.

## Campaign Material

Use one `runs/task_development/<campaign>/` directory:

- `work.md`: scope, current goal/state, owners/resources, consequential decisions, evidence pointers, and next work. Lead-owned.
- `tasks.md`: task/skill coverage and verified or blocked outcomes. Designer responsibility; a named combined-role owner may maintain it.
- `audit.md`: original issue evidence, recommendations, decisions referenced from `work.md`, and observed correction benefits. Auditor-owned.
- Original action logs/checkpoints/media: source evidence, not a second manually synchronized task database.

Record short updates rather than duplicating logs. Reports follow repository policy and never gate the next robot action. Keep temporary material in the campaign directory and clean only inspected, unreferenced files.

Campaign access and lifecycle are defined in [experiments](protocols/experiments.md#access-and-ownership) and the [Lead role](roles/lead.md#campaign-lifecycle). Model choices come from the model table; report substitutions. Merge product model overrides into a campaign-local config passed to the runner, not package defaults.
