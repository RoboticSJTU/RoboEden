"""Adapt and deterministically validate jointly generated scene sequences.

No model repair, predicate alignment, invented provenance or snapshot expansion
is performed here. Physical grounding beyond explicit IDs remains a VLM claim.
"""

from copy import deepcopy
from itertools import combinations, product
import json
import re

from roboeden.stages.task_imagination.task_graph.predicates import apply_effect, declarations, expression, literals, parse_expression
from .entities import allowed_ids, manipulation_aliases
from roboeden.stages.task_imagination.task_graph.verify_paths import verify_records


def _checked(value, symbols, arities):
    result = literals(value, symbols)
    for _, predicate, arguments in result:
        if arities.get(predicate) != len(arguments):
            raise ValueError(f"Undeclared predicate or wrong arity: {predicate}")
    return result


def _sources(result):
    """Compute origins only along reachable prefixes; preserve state_after."""
    issues = []
    try:
        symbols = {item["pddl_name"]: item["pddl_name"] for item in result["objects"]}
        arities = declarations(result["predicates"])
        initial = _checked(result["initial_state"], symbols, arities)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        initial = None
        issues.append({"kind": "source_initial_error", "message": str(error)})
    for path in result["paths"]:
        state = initial
        origins = {value: 0 for value in state} if state is not None else {}
        for index, step in enumerate(path["atomic_steps"], 1):
            step["precondition_sources"] = []
            if state is None:
                continue
            try:
                precondition = _checked(step["precondition"], symbols, arities)
                effects = _checked(step["effect"], symbols, arities)
                step["precondition_sources"] = [
                    {"literal": expression([value])[5:-1], "source_step": origins[value]}
                    for value in sorted(precondition) if value in origins]
                missing = precondition - state
                if missing:
                    issues.append({"kind": "missing_precondition", "path_id": path["path_id"],
                                   "step": index, "literals": sorted(missing)})
                    state = None
                    continue
                state = apply_effect(state, effects)
                for sign, predicate, arguments in effects:
                    origins.pop((not sign, predicate, arguments), None)
                    origins[(sign, predicate, arguments)] = index
            except (ValueError, KeyError, TypeError, IndexError) as error:
                issues.append({"kind": "source_symbol_error", "path_id": path["path_id"],
                               "step": index, "message": str(error)})
                state = None
    return issues


def adapt_joint_response(scene_id, tasks, entities, response):
    """Copy the shared model into original task records without fixing its facts.

    Missing or duplicate task records and unusable container shapes are fatal
    structural errors. Symbolic errors are preserved for final validation.
    """
    if not isinstance(response, dict) or not isinstance(response.get("tasks"), list):
        raise ValueError("Joint response must contain a tasks list")
    for field in ("objects", "predicates"):
        if not isinstance(response.get(field), list):
            raise ValueError(f"Joint response requires shared {field}")
    modern = "initial_state" in response
    if modern and scene_id != response["scene_id"]:
        raise ValueError("Sequence scene mismatch")
    expected = [task["name"] for task in tasks]
    names = [task["task_name"] for task in response["tasks"]]
    if len(set(expected)) != len(expected) or len(set(names)) != len(names):
        raise ValueError("Duplicate task identity")
    if set(expected) != set(names):
        raise ValueError(f"Joint task coverage mismatch: missing={sorted(set(expected)-set(names))}, "
                         f"unknown={sorted(set(names)-set(expected))}")
    generated = {task["task_name"]: task for task in response["tasks"]}
    records = []
    for task in tasks:
        entry = generated[task["name"]]
        if not isinstance(entry.get("paths"), list):
            raise ValueError("Task paths must be a list")
        for path in entry["paths"]:
            if not isinstance(path, dict) or not isinstance(path.get("atomic_steps"), list):
                raise ValueError("Each path requires an atomic_steps list")
            if not all(isinstance(step, dict) for step in path["atomic_steps"]):
                raise ValueError("Each atomic step must be an object")
        result = {key: deepcopy(value) for key, value in entry.items() if key != "task_name"}
        result.update(objects=deepcopy(response["objects"]), predicates=deepcopy(response["predicates"]))
        if modern:
            result.update(initial_state=response["initial_state"],
                          predicates=[dict(declaration=d) for d in response["predicates"]])
        record = {"scene_id": scene_id, "task": deepcopy(task), "status": "generated",
                  "related_entities": deepcopy(entities), "decomposition": result,
                  "joint_generation": {"scope": "scene", "expected_task_names": expected,
                                       "preserves_compact_state_after": True}}
        record["validation_issues"] = _sources(result)
        records.append(record)
    return records


def _inventory(items):
    return sorted(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in items)


def _forbidden(name):
    return (any(token in name for token in ("visible", "visibility", "occluded", "occlusion",
                                           "revealed", "observable", "observability", "trajectory", "waypoint"))
            or name in {"handempty", "hand-empty", "task-complete", "task-completed", "task-done",
                        "failed", "failure", "success"}
            or re.match(r"(?:robot|arm|gripper|joint-angle|joint-position)(?:-|$)", name) is not None)


def _indexed(items, key):
    result = {item[key]: item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Duplicate {key}")
    return result


def _path_states(record, path_id):
    result = record['decomposition']
    symbols = {obj['pddl_name']: obj['simulator_id'] for obj in result['objects']}
    paths = _indexed(result['paths'], 'path_id')
    if path_id not in paths:
        raise ValueError(f"Unknown aligned path: {path_id}")
    state = literals(result['initial_state'], symbols)
    states = [state]
    for step in paths[path_id]['atomic_steps']:
        state = apply_effect(state, literals(step['effect'], symbols))
        states.append(state)
    return states


def validate_aligned_paths(records, alignments):
    tasks = {record['task']['name']: record for record in records}
    for pair in alignments:
        if pair['left_task'] == pair['right_task'] or any(pair[key] not in tasks for key in ('left_task', 'right_task')):
            raise ValueError('Aligned paths must reference two known tasks')
        left = _path_states(tasks[pair['left_task']], pair['left_path'])
        right = _path_states(tasks[pair['right_task']], pair['right_path'])
        if left != right:
            differences = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
            raise ValueError(f"Aligned success states differ: {pair['left_task']} / {pair['right_task']}, steps {differences}, lengths {len(left)}/{len(right)}")


def _validate_comparisons(records, response):
    tasks = {record["task"]["name"]: record for record in records}
    groups = response["equivalent_task_groups"]
    alignments = response["aligned_paths"]
    differences = response["different_method_paths"]
    if not all(isinstance(value, list) for value in (groups, alignments, differences)):
        raise ValueError("Equivalence and path comparisons must be lists")
    seen = set()
    for group in groups:
        members = group["tasks"]
        if (not isinstance(members, list) or len(members) < 2 or len(set(members)) != len(members)
                or not set(members) <= tasks.keys() or seen.intersection(members)):
            raise ValueError("Invalid or overlapping equivalent task group")
        if not group.get("reason") or not group.get("goal"):
            raise ValueError("Equivalent task groups require goal and reason")
        seen.update(members)
    covered = set()
    for pair in alignments + differences:
        left, right = pair["left_task"], pair["right_task"]
        if (left == right or not pair.get("reason") or not any(
                {left, right} <= set(group["tasks"]) for group in groups)):
            raise ValueError("Path comparisons require two equivalent tasks and a reason")
        for side in ("left", "right"):
            name, path_id = pair[f"{side}_task"], pair[f"{side}_path"]
            if name not in tasks or path_id not in {p["path_id"] for p in tasks[name]["decomposition"]["paths"]}:
                raise ValueError("Path comparison references an unknown task or path")
        key = tuple(sorted(((left, pair["left_path"]), (right, pair["right_path"]))))
        if key in covered:
            raise ValueError("Duplicate or contradictory path comparison")
        covered.add(key)
    for group in groups:
        for left, right in combinations(group["tasks"], 2):
            for a, b in product(tasks[left]["decomposition"]["paths"], tasks[right]["decomposition"]["paths"]):
                key = tuple(sorted(((left, a["path_id"]), (right, b["path_id"]))))
                if key not in covered:
                    raise ValueError(f"Equivalent task paths lack a comparison: {left}/{right}")
    validate_aligned_paths(records, alignments)


def validate_joint_records(records, response, entities):
    """Report symbolic validity, explicit infeasibility and alignment separately."""
    issues = []
    def issue(kind, message, **location):
        issues.append({"kind": kind, "message": str(message), **location})

    modern = "initial_state" in response
    model = [dict(declaration=d) for d in response["predicates"]] if modern else response["predicates"]
    allowed = allowed_ids(entities)
    aliases = manipulation_aliases(entities)
    canonical = {aliases.get(identifier, identifier) for identifier in allowed}
    names = [record["task"]["name"] for record in records]
    try:
        requested = [task["task_name"] for task in response["tasks"]]
        if len(set(names)) != len(names) or len(set(requested)) != len(requested) or set(names) != set(requested):
            raise ValueError("Task coverage differs between records and response")
        for record in records:
            if set(record.get("joint_generation", {}).get("expected_task_names", names)) != set(names):
                raise ValueError("Task coverage differs from original requested task set")
        if len({record["scene_id"] for record in records}) > 1:
            raise ValueError("Joint records must belong to one scene")
    except (ValueError, KeyError, TypeError) as error:
        issue("task_coverage", error)

    for record in records:
        task = record["task"]["name"]
        result = record["decomposition"]
        try:
            if (_inventory(result["objects"]) != _inventory(response["objects"])
                    or _inventory(result["predicates"]) != _inventory(model)):
                issue("shared_vocabulary", "Task model differs from the common scene model", task=task)
            symbols, identifiers = {}, set()
            for item in result["objects"]:
                name, identifier = item["pddl_name"], item["simulator_id"]
                if not re.fullmatch(r"[a-z][a-z0-9-]*", name) or name in symbols:
                    raise ValueError(f"Duplicate or invalid object symbol: {name}")
                if identifier not in canonical or aliases.get(identifier, identifier) != identifier or identifier in identifiers:
                    raise ValueError(f"Unknown, noncanonical or duplicated simulator ID: {identifier}")
                symbols[name] = identifier
                identifiers.add(identifier)
            arities = declarations(result["predicates"])
            for predicate in result["predicates"]:
                name = parse_expression(predicate["declaration"])[0]
                if _forbidden(name):
                    raise ValueError(f"Forbidden visibility or robot-state predicate: {name}")
                if not modern and (not isinstance(predicate.get("meaning"), str) or not predicate["meaning"].strip()):
                    raise ValueError(f"Predicate requires a meaning: {name}")
            initial = _checked(result["initial_state"], symbols, arities)
            feasible, paths = result["feasible"], result["paths"]
            if type(feasible) is not bool or not isinstance(paths, list):
                raise ValueError("feasible must be a boolean and paths must be a list")
            if not modern and (not isinstance(result.get("assessment"), str) or not result["assessment"].strip()):
                issue("assessment", "Missing task assessment", task=task)
            if not modern and not isinstance(result.get("unsupported_parts"), list):
                issue("unsupported_parts", "unsupported_parts must be a list", task=task)
            if feasible and (not paths or any(path.get("complete", modern) is not True for path in paths)):
                issue("feasibility", "Feasible tasks require only complete paths and at least one path", task=task)
            if modern and (initial != _checked(response["initial_state"], symbols, arities) or not _checked(result["required_initial_facts"], symbols, arities) <= initial or bool(paths) != feasible):
                issue("scene_state_or_feasibility", "Invalid Sequence contract", task=task)
            if not feasible and (len(paths) > 1 or any(path.get("complete") is not False for path in paths)):
                issue("feasibility", "Infeasible tasks may have at most one incomplete prefix", task=task)
            path_ids = [path["path_id"] for path in paths]
            if len(set(path_ids)) != len(path_ids) or any(not isinstance(value, str) or not value for value in path_ids):
                issue("path_identity", "Duplicate or invalid path IDs", task=task)
            for path in paths:
                for field in (() if modern else ("method", "final_completion")):
                    if not isinstance(path.get(field), str) or not path[field].strip():
                        issue("path_description", f"Path requires {field}", task=task, path_id=path["path_id"])
                state = initial
                if not path["atomic_steps"] and not (feasible and path.get("complete", modern) is True and initial):
                    issue("empty_path", "A zero-step path requires a nonempty initial state and an already satisfied complete goal", task=task, path_id=path["path_id"])
                for step in path["atomic_steps"]:
                    if type(step.get("index")) is not int:
                        raise ValueError("Step index must be an integer")
                    if not isinstance(step.get("object_ids"), list) or any(
                            identifier not in identifiers for identifier in step["object_ids"]):
                        raise ValueError("Step object_ids must use declared canonical simulator IDs")
                    for field in (("instruction",) if modern else ("instruction", "completion")):
                        if not isinstance(step.get(field), str) or not step[field].strip():
                            raise ValueError(f"Step requires {field}")
                    precondition = _checked(step["precondition"], symbols, arities)
                    effects = _checked(step["effect"], symbols, arities)
                    _checked(step["state_after"], symbols, arities)
                    if state is not None and precondition <= state:
                        for sign, predicate, arguments in effects:
                            if not sign and (True, predicate, arguments) not in state:
                                issue("unestablished_deletion", f"Deletion lacks a positive source: {predicate}{arguments}",
                                      task=task, path_id=path["path_id"], step=step["index"])
                        state = apply_effect(state, effects)
                    else:
                        state = None
        except (ValueError, KeyError, TypeError, IndexError) as error:
            issue("model_error", error, task=task)
        for problem in record.get("validation_issues", []):
            issues.append({**problem, "task": task})

    reports = verify_records(records)
    task_reports = []
    for report in reports:
        record = next(item for item in records if item["task"]["name"] == report["task"])
        result = record["decomposition"]
        no_path = result.get("feasible") is False and result.get("paths") == []
        task_errors = [item for item in issues if item.get("task") == report["task"]]
        accepted = (report["valid"] or no_path) and not task_errors
        task_reports.append({"task": report["task"], "valid": accepted,
                             "status": "explicit_infeasible" if no_path else report["status"],
                             "feasible": result.get("feasible"), "verification": report})
        if not report["valid"] and not no_path:
            issue("path_validation", report.get("error", "Path verification failed"), task=report["task"])
    try:
        if not modern:
            _validate_comparisons(records, response)
    except (ValueError, KeyError, TypeError, IndexError) as error:
        issue("path_alignment", error)
    valid = not issues and all(item["valid"] for item in task_reports) and len(task_reports) == len(records)
    return {"valid": valid, "status": "verified" if valid else "invalid", "issues": issues,
            "tasks": task_reports, "task_count": len(records),
            "explicit_infeasible_count": sum(item["status"] == "explicit_infeasible" for item in task_reports),
            "feasible_count": sum(item["feasible"] is True for item in task_reports),
            "aligned_path_pairs": len(response["aligned_paths"]) if isinstance(response.get("aligned_paths"), list) else 0,
            "physical_validation": "Model assessment only; no motion planning or simulator execution"}
