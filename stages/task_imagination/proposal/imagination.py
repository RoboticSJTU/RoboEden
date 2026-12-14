"""Validate the single Imagine response against its reconstruction inventory."""

import re

from .observation import names, reference_ids, sequence_entities


def imagined_scene(tasks, config):
    if not isinstance(tasks, list):
        raise ValueError("Expected a task array")
    seen = set()
    objects = set(reference_ids(config))
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"name", "instruction", "relevant_objects"}:
            raise ValueError("Expected name, instruction and relevant_objects only")
        name = task["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in seen:
            raise ValueError("Expected unique snake_case task names")
        seen.add(name)
        if not isinstance(task["instruction"], str) or not task["instruction"].strip():
            raise ValueError("Expected a nonempty language instruction")
        if not objects.issuperset(names(task["relevant_objects"], allow_empty=True)):
            raise ValueError("Task references unknown object or scoped joint IDs")
    return {"entities": sequence_entities(config), "tasks": tasks}
