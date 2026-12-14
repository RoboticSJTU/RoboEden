# Iterate on prompts

Each `.md.j2` is trusted prompt text, rendered with Jinja and strict undefined variables.
Values supplied by a scene, user or reviewer are data; they are never evaluated as
templates. JSON context fields are serialized without HTML escaping. There is no model
connection in the renderer or preview.

| Change | Template | Inputs selected by the workflow |
|---|---|---|
| Task scope, coverage, allowed objects, single-arm feasibility | [Imagination system](design/imagination/system.md.j2) and [user](design/imagination/user.md.j2) | Named initial RGB views, camera/arm/gripper summary, object and joint inventory, phase |
| Clarification or final task selection | [Questions](design/imagination/questions.md.j2), [instruction guidance](design/imagination/guidance.md) | Phase, optional confirmations, scene metadata |
| Task decomposition and skill boundaries | [Sequence system](design/sequence/system.md.j2), [planning guidance and skill boundaries](design/sequence/guidance.md), [output contract](design/sequence/schema.md.j2), [image grounding](design/sequence/grounding.md.j2), [user](design/sequence/user.md.j2) | Original tasks and scene ID, plus the same validated observation packet as Imagine |
| Evidence-driven full-scene specification revision | [Revision](design/revision.md.j2) | Original response, coordinator feedback and bound evidence images |
| Single-scene supervisor and local path repair | [Capability labels](campaign/supervisor/label_families.md.j2), [joint selection](campaign/supervisor/select_bundle.md.j2), [watchdog review](campaign/supervisor/review.md.j2), [local Sequence](campaign/local_sequence/system.md.j2) | One scene, compatible task bundles, verified experience, vacancies, named actions and observed changes |
| Legacy campaign queue, skill applicability, feasibility, redesign, failed transition or blocker review | [Campaign reviewer instructions](campaign/) | Structured JSON brief and optional actual images |
| First development assignment, alternate route, C0 replay, trusted root, attempt reporting | [Stage 3 work orders](stage3/) | Pinned task/route, paths, seat and shell-quoted official command |

The [request adapters](../../stages/task_imagination/proposal/requests.py) validate modes and supply values.
Python owns tool invocations, retries, output schemas/validators, scheduling and acceptance.
A wording change belongs here. A new field, response shape or execution policy also needs
a matching change in the consuming code and tests.

## Agent guidance

Each support model role has a dedicated `guidance.md`, included by its production prompt.
Keep role, inputs and output contract in the main template. Put short, actionable hints
and lessons in guidance; do not repeat them in both places. Follow this convention for
each new agent. Stage 3 handoff templates are work orders, not extra model roles.

[Imagine](design/imagination/system.md.j2) chooses practical goals, then lists the
participating inventory objects in the same response. Sequence generation owns the
shared physical state vocabulary.

## Preview and compare

From the repository root, in the main Python environment:

```bash
python -m roboeden.services.prompts.preview --list
# Use the scene directory produced by --prepare-only (no model call).
python -m roboeden.services.prompts.preview design/imagination --packet "$DESIGN/observations/$SCENE"
python -m roboeden.services.prompts.preview campaign/feasibility
```

For sequence generation, supply a JSON object with `scene_id`, `tasks`, `scene_config` and
`status`. For the campaign development profile set
`planning_mode: "development"`. Example:

```bash
python -m roboeden.services.prompts.preview design/sequence --context - <<'JSON'
{"scene_id":"example","tasks":[{"name":"lift_cup","instruction":"Lift the cup","relevant_objects":["cup"]}],"scene_config":{"objects":[{"name":"cup","joints":[]}]},"status":{"arm_count":1,"camera_names":["wrist"],"camera_count":1,"grippers":[{"max_opening_m":0.08,"usable_depth_m":0.05}]},"planning_mode":"development"}
JSON
```

Design previews emit the production request: `system`, `user`, and for final Imagine
the scene-bound inventory tool scope (for revisions, any evidence image references). Campaign previews show the reviewer instructions, not the
live board brief; Stage 3 previews show the handoff text and require its template fields.
Use the same context before and after an edit to compare the two previews.
The commands above run locally without a simulator or a model.

The renderer reads the templates for each request. An actual design run retains its
rendered `prompt.json`; the cache key includes the rendered message, ordered camera names and image bytes, model and
generation settings. Use a new output directory for changed inputs, rather than replacing
old evidence. The sequence instructions were translated to English during extraction;
their rendered bytes differ from older cached Chinese messages. Offline assembly of
previously recorded designs does not require regenerating them.

Only the host-side prompts belong in this library. The independent
[asset-conversion](../mcps/asset_conversion/src/asset_conversion_mcp/instructions.md) and
[robot-spheres](../mcps/robot_spheres/src/robot_spheres_mcp/instructions.md) MCPs ship their
own instruction files inside their wheels. Tool schemas/docstrings, existing skill manuals,
and Stage 3 role documents are separate interfaces.

## Supervised Stage 3 handoffs

The host sends the trusted launch relay both the full Lead input and one shell-quoted launcher command. The same input goes to launcher stdin; task text never becomes shell code. A relay-only interruption starts the first isolated Lead on that assignment. An existing isolated Lead resumes its exact thread with the current task, sequence and continuation guidance. A relay reply or PID is not evidence of a running Lead.

The [Lead](../../stages/skill_learning/practice/prompts/lead.md) owns one task; [specialist role files](../../stages/skill_learning/practice/team/roles/) specify what each specialist receives and returns to its assigning lead. The [client contract](../../stages/skill_learning/practice/protocol.md) defines named events, evidence and acknowledgments. The independent planner receives the instruction and observations, not the development sequence. The [assessor](../../stages/skill_learning/practice/prompts/l5_review.md) returns a review of original evidence; the supervisor alone accepts and publishes.
