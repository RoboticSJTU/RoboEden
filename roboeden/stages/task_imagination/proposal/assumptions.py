"""Structural contract for task planning under development assumptions.

These checks enforce explicit reporting, not the physical truth of a model's
claims. Symbolic path validation and eventual simulator execution remain separate.
"""
from copy import deepcopy


def _nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def validate_development_assumptions(response):
    """Return copied per-task assumptions, rejecting inconsistent declarations."""
    if not isinstance(response, dict) or not isinstance(response.get("tasks"), list):
        raise ValueError("Development response requires a tasks list")
    result = {}
    for task in response["tasks"]:
        if not isinstance(task, dict) or not _nonempty_string(task.get("task_name")):
            raise ValueError("Each development task requires a nonempty task_name")
        name = task["task_name"]
        if name in result:
            raise ValueError(f"Duplicate development task: {name}")
        assumptions = task.get("execution_assumptions")
        if not isinstance(assumptions, list):
            raise ValueError(f"{name}: execution_assumptions must be a list")
        for assumption in assumptions:
            if not isinstance(assumption, dict) or not all(
                _nonempty_string(assumption.get(field))
                for field in ("condition", "validation")
            ):
                raise ValueError(
                    f"{name}: each execution assumption requires nonempty condition and validation"
                )
        conflicts = task.get("known_conflicts")
        if not isinstance(conflicts, list) or not all(_nonempty_string(item) for item in conflicts):
            raise ValueError(f"{name}: known_conflicts must be a list of nonempty strings")
        feasible = task.get("feasible")
        if type(feasible) is not bool:
            raise ValueError(f"{name}: feasible must be a boolean")
        if not feasible and not conflicts:
            raise ValueError(f"{name}: infeasible requires a known conflict; uncertainty alone is insufficient")
        if feasible and conflicts:
            raise ValueError(f"{name}: feasible task cannot declare known conflicts")
        result[name] = deepcopy({
            "execution_assumptions": assumptions,
            "known_conflicts": conflicts,
        })
    return result


def attach_development_assumptions(records, response):
    """Copy records and annotate decompositions using matching response tasks."""
    assumptions = validate_development_assumptions(response)
    if not isinstance(records, list):
        raise ValueError("Development records must be a list")
    names = []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("task"), dict):
            raise ValueError("Each development record requires a task object")
        name = record["task"].get("name")
        if not _nonempty_string(name):
            raise ValueError("Each development record requires a nonempty task name")
        if not isinstance(record.get("decomposition"), dict):
            raise ValueError(f"{name}: development record requires a decomposition object")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate development record task")
    if set(names) != set(assumptions):
        raise ValueError("Development record task coverage mismatch")
    copied = deepcopy(records)
    for record in copied:
        record["decomposition"].update(deepcopy(assumptions[record["task"]["name"]]))
        record["decomposition"]["planning_basis"] = "assumed_feasible_for_development"
    return copied
