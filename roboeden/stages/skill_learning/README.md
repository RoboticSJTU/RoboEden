# 03 · Skill Learning

The `develop` phase selects tasks from the [multi-task graph](../task_imagination/README.md).
The [supervisor](supervisor/practice.py) monitors practice in the replica.
See [Section III-B and Fig. 2](https://arxiv.org/html/2612.08837v1) and the
[offline workflow](../../../README.md#offline-learning-pipeline).

## How practice starts

`roboeden learn --phase develop` uses the [supervisor](supervisor/practice.py).
It assigns a task and prepares the workspace before launching the
[Lead](practice/prompts/lead.md). The [supervised profile](practice/stage.toml)
leaves the skill server to the active client or independent planner so they
can take turns controlling the replica.

The [direct launcher profile](stage.toml) initializes a workspace from the
same seed and exposes the skills MCP for standalone development. Both
profiles use the same runtime and isolation rules. Supervision refers to
task scheduling and evidence review.

## Multi-agent coding team

The [role configuration](agents/config.toml) uses stable role identifiers.
The role documents define responsibilities. [Supervised practice](practice/README.md)
defines how a lead actually receives an assignment and an isolated product.

| Paper responsibility | Role or implementation |
|---|---|
| Team Lead | [lead](agents/roles/lead.md) |
| System Developer | [platform_engineer](agents/roles/platform_engineer.md) |
| Task Planner Developer | [planner_engineer](agents/roles/planner_engineer.md) |
| Skill development, manipulation, active perception, robustness and efficiency | [Skill development team](agents/roles/action_skill_team/) |
| Evidence Reviewer | [auditor](agents/roles/auditor.md) |

## Closed-loop practice

1. [Schedule work](supervisor/planning.py) and prepare a [lane](campaign/assignment.py)
   with a verified route and a private copy of the [product seed](seed/README.md).
2. Use [shared tools](../../../runtime/libraries/README.md), code examples and earlier experience
   to author an observation-conditioned policy. Inspect execution feedback before
   retrying or proposing a [graph revision](supervisor/revision.py).
3. Review the [standalone and full-task evidence](supervisor/acceptance.py).
   Preserve action receipts, including failed or interrupted attempts.
4. [Publish a verified revision](practice/products.py). The coordinator exports
   a [pack](../../../runtime/packs/README.md) for [Deployment](../deployment/README.md).

The skill library stores policies. The experience library records observations
that guide skill development and planning. The task planner is a product of
the team. A planner decision alone cannot validate a policy.
