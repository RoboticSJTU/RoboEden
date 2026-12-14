"""Validate mode combinations and supply structured data to prompt templates."""

import json

from roboeden.services.prompts import render_prompt
from .observation import reference_ids, validate_summary
from .entities import manipulation_aliases


def embodiment(status):
    count = status.get("arm_count") if isinstance(status, dict) else None
    if type(count) is not int or count != 1:
        raise ValueError("robot_status.arm_count must be 1")
    return count


def _messages(group, **data):
    return {role: render_prompt(f"design/{group}/{role}.md.j2", **data) for role in ("system", "user")}


def build_imagination_prompt(status, scene_config=None, *, clarify=False, confirmations=None):
    """Render only the validated summaries; the transport supplies the labeled RGBs."""
    validate_summary(status, scene_config)
    if clarify and confirmations is not None:
        raise ValueError("A clarification request cannot include confirmations")
    messages = _messages("imagination", clarify=clarify, config=scene_config, status=status, confirmations=confirmations)
    if not clarify:
        # Host-side scope for the read-only MCP; also binds it to the request fingerprint.
        messages["inventory_check"] = {"version": 2, "reference_ids": reference_ids(scene_config)}
    return messages


def _task_inputs(tasks):
    # Do not forward host metadata or the obsolete vocabulary from archived catalogs.
    return [
        {"task_name": task["name"] if "name" in task else task["task_name"],
         "instruction": task["instruction"] if "instruction" in task else task["description"],
         "relevant_objects": task["relevant_objects"]}
        for task in tasks
    ]


def build_joint_prompt(scene_id, tasks, scene_config, status, *, planning_mode="evidence"):
    """Sequence consumes the exact same validated reconstruction summaries as Imagine."""
    validate_summary(status, scene_config)
    if planning_mode not in ("evidence", "development"):
        raise ValueError("Invalid planning mode")
    messages = _messages("sequence", payload=dict(scene_id=scene_id, tasks=_task_inputs(tasks)),
                     config=scene_config, status=status, arms=embodiment(status),
                     development=planning_mode == "development")
    messages["sequence_check"] = dict(version=2, scene_id=scene_id, task_names=[t["task_name"] for t in _task_inputs(tasks)],
                                      reference_ids=reference_ids(scene_config))
    return messages


build_scene_sequence_prompt = build_joint_prompt


def build_revision_prompt(scene, original_response, feedback, evidence):
    # A revision addresses an existing graph (possibly with derived regions and aliases),
    # not a new reconstruction packet. Preserve those IDs when binding revision evidence.
    entities = scene["entities"]
    payload = dict(scene_id=scene["scene_id"], tasks=_task_inputs(scene["tasks"]), entities=entities,
                   entity_aliases=manipulation_aliases(entities))
    status = scene["robot_status"]
    data = dict(payload=payload, config=None, status=status, arms=embodiment(status), derived=True, development=True)
    messages = dict(system=render_prompt("design/revision/legacy-system.md.j2", **data),
                    user=render_prompt("design/sequence/user.md.j2", **data))
    messages["system"] += "\n" + render_prompt("design/revision.md.j2")
    messages["user"] += "\n" + json.dumps(dict(original_joint_response=original_response,
                                              coordinator_feedback=feedback, evidence=evidence), ensure_ascii=False)
    images = [entry for entry in evidence if entry.get("content_type", "").startswith("image/")]
    if images:
        messages["evidence_images"] = images
    return messages
