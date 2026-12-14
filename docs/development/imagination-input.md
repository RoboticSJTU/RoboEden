# Reconstruction input for task imagination

Use the same inputs as Stage 3: one Reconstruction agent bundle directory and its matching
runtime TOML. Run in the Stage 3 simulation environment. There is no default scene
and no path from an original-scene capture or demonstration into generation.

```bash
DELIVERY=runs/reconstruction/cd001
DESIGN=runs/task_design/cd001-design
python -m roboeden.stages.task_imagination.run_roboeden_task_design \
  --input "$DELIVERY/agent_bundle" --agent-config "$DELIVERY/agent_config.toml" \
  --output "$DESIGN" --prepare-only
python -m roboeden.services.prompts.preview design/imagination --packet "$DESIGN/observations/cd001"
```

Preparation takes no robot actions and makes no model request. It uses the Stage 3
scene loader and an unstepped initial reset. The prepared scene directory
contains the three inputs below. Image references are relative to that directory.

| Input | Exact content | What it means |
|---|---|---|
| `agent_view.json` | Ordered list of `{"camera_name":"wrist","image":"view-0.png"}` entries | One initial RGB per public robot camera, then one reference RGB per camera, in the same order, only for scenes with movable joints. The transport sends a text label followed immediately by that image, not a file path or a contact sheet. |
| `robot_status.json` | `camera_count`, `camera_names`, `arm_count`, `grippers` | One gripper per arm; each has only `max_opening_m` and `usable_depth_m`. These are the full width and approach depth of the open grasp volume, not current gripper position or fingertip offset. The current Stage 3 runtime exposes one arm chain and gripper. |
| `scene_config.json` | `{"objects":[{"name":"cup","joints":[]},{"name":"cabinet","joints":["door_slide"]}]}` | Exact reconstructed object names and local, non-fixed URDF joint names per object. No joint value, limit, pose, mass, geometry, region, or implicit claim about root mobility. |

Each optional second-set entry has the same camera ID and an explicit state, e.g.
`{"camera_name":"wrist","state":"opposite_joint_limits","image":"joint-endpoints-0.png"}`.
A two-camera articulated scene therefore has four images, not three. A fresh copy of the
same reconstruction is reset without stepping: each movable **scene** joint is set to the
limit farthest from its initial position (upper on a tie). All are shown simultaneously.
The robot, gripper and loose objects keep their initial poses. This is a visual aid for
Imagine, clarification and Sequence, not a reachable state or a new camera. Sequence receives
the same images, labels, robot summary and object/joint inventory as Imagine, plus only
the scene ID and the original task list. The host registry and aliases are not Sequence inputs. With no movable scene joint, no reference is produced or requested.
Actual initial values, limits, requested endpoints and readbacks are archived in
`joint_endpoint_evidence.json` on the host only. Historical packets without the reference
remain readable for offline review; use a fresh output to generate with the new format.

Depth, calibration, meshes, recorded demonstrations, evaluation-camera images and raw robot
or scene configuration are not model inputs. The run retains a separate host-side source
fingerprint and a first-view thumbnail for older reporting tools. Neither is attached to
Imagine. A missing camera, incompatible robot calibration or changed packet fails before
the model call. Cache identity includes camera names, reference state, order and image contents.

Use the same command without `--prepare-only` and with `--stage imagine` for task
imagination only, or omit `--stage` to continue through sequence generation and graph
validation. The optional clarification pass uses exactly the same packet; on resumption
only the matching question/answer records are added. Choose a fresh output for a changed
prompt, scene or planning mode. Offline assembly of historical single-image runs remains
available; their original inputs are not accepted by the new generation entry point.

Imagine returns one ordered array of tasks with exactly `name`, `instruction` and
`relevant_objects` (distinct object IDs or scoped movable joint IDs: `object__joint`). One Imagine agent chooses the goals and calls
the read-only [inventory MCP](../../roboeden/services/mcps/imagine_inventory/server.py) with
`{"by_task":{"store_bottle":["bottle","cabinet","cabinet__door_slide"]}}`. The host binds the authoritative
object and joint IDs from this scene; the agent cannot supply its own inventory. On failure, the
tool reports unknown or repeated IDs per task and lists allowed names. Fix the draft
and recheck the whole batch before submission, including an empty map for no tasks.
The final object lists must match the last successful check. Receipts are retained
under `imagination/<scene>/response_metadata.json`; this check does not establish
semantic completeness or physical feasibility. Codex uses a per-request stdio MCP;
SDK models need tool calling and use the same MCP through a function-tool bridge. The sequence agent receives the
goals and participating objects and builds its own shared state vocabulary. Historical
two-pass runs remain offline evidence; use a fresh directory for new designs.

For operator priorities use `python -m roboeden.services.scene_tools.design_scene_operators` with
the same arguments. It writes priorities alongside the design on successful full runs.
By default, generation reads [the model policy](../../roboeden/services/config/task-design-models.toml);
no model flag is required. The supplied defaults use the existing Codex ChatGPT login.
For SDK-backed calls, set a bare model ID and configure SDK credentials. See
[model selection and overrides](../../roboeden/stages/task_imagination/README.md#model-and-reasoning-settings).
Preparing inputs or previewing prompts does not require credentials.

To review all instructions from a completed single-pass Imagine run, run
`python -m roboeden.stages.task_imagination.reporting.imagination "$DESIGN"` and open the resulting
`instructions.html`. Rendering does not call a model.

See the [projection](../../roboeden/stages/task_imagination/proposal/reconstruction.py), [packet validator](../../roboeden/stages/task_imagination/proposal/observation.py),
[imagination prompts](../../roboeden/services/prompts/design/imagination/) and [campaign handoff](stage3-scene-campaign.md).

## Versioned experimental reruns

From the repository root in the project Python environment:

```bash
python -m roboeden.stages.task_imagination.rerun_imagine ts001 cd001 ws001 dw001 \
  --reconstruction-root runs/reconstruction --workers 4
```

Omit the optional packet source to render the reconstruction anew. If specified,
only named camera packets are copied; the generator verifies their fingerprints
against Reconstruction before making a fresh request. No model responses are reused.
Each invocation creates a unique UTC/UUID folder under `runs/task_design/experiments`
and retains successful, failed and partial runs separately. Do not delete or replace
them on retry. A running receipt without an end event is not a completed experiment.

`experiment.json` records wall time, scene outcomes, command lines and Git revision;
`source.zip` and `model-policy.toml` snapshot relevant working-tree sources and settings.
Per scene, retain inputs, stdout/stderr, request/scene durations, original task order,
raw and parsed output, inventory receipts and a review page. `conversation.jsonl`
records public system/user/assistant messages and tool arguments and results with UTC
timestamps. Its relative media paths resolve within the request folder. Do not capture
private reasoning, credentials, environment dumps or unrelated desktop conversations.
The batch verifier compares the transcript with retained inputs, raw output and tool
exchanges before accepting the scene. `sha256.json` hashes every final artifact except
itself. Verify from Python with `checksums(batch) == json.loads((batch / "sha256.json").read_text())`
using `checksums` from `roboeden.stages.task_imagination.rerun_imagine` and a `Path` for `batch`.

## Official Imagine baseline

For downstream development using accepted Imagine results, start from
`runs/task_design/baselines/current/tasks.json` (repository-root-relative), not the newest
experiment by timestamp. Resolve `current` once and record the version and catalog hash
from its sibling `manifest.json`. The catalog keeps each selected scene and its original
task order; the manifest identifies the source batch, checksums and review for each scene.
A rerun is a candidate only. To adopt a change, create a new version and explicitly
repoint `current`; do not overwrite a published version or its source experiments.
