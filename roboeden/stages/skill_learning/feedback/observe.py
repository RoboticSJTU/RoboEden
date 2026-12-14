"""Monitor verified Stage 3 attempt records and refresh pending task priorities."""

import argparse
from pathlib import Path

from roboeden.stages.skill_learning.campaign.versions import blocked_operators, design_records, design_snapshot, design_version, shared_operator_id
from .ranking import diagnose_after_failure, failure_review_context, review_skill_diary
from roboeden.stages.skill_learning.edge_io import digest, inside, mirror_cases, publish_attempt, read_json, validate_attempt, write_atomic
from .feasibility import execution_assessment, feasibility_summary, queue_feasibility_review, stopped_tasks


def observe_campaign(root, lanes, *, revise_specification=None):
    root = Path(root).resolve()
    design = design_snapshot(root)
    graph, base, tasks = design["graph"], design["classes"], design["candidates"]
    active = read_json(root / "assignments.json")
    registry = root / "experience_registry"
    ledger_path = root / "review-status.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"processed": {}, "reviews": {}, "diary": []}
    version = design["version"]
    compatible = {version, *design["ancestors"]}
    known_attempts = {}
    for lane in map(lambda p: Path(p).resolve(), lanes):
        plan_path = lane / "edge-plan.json"
        if not plan_path.exists():
            continue
        original = read_json(plan_path)
        for path in sorted((lane / "edge-attempts").glob("*.json")):
            key = lane.name + "/" + path.name
            try:
                current = digest(path)
                prior = ledger["processed"].get(key)
                if prior and prior != current:
                    raise ValueError("An immutable attempt was edited: " + key)
                attempt = read_json(path)
                plan = read_json(inside(lane, attempt["edge_plan"])) if attempt.get("edge_plan") else original
                if plan["scene_id"] != graph["scene_id"] or plan["graph_version"] not in compatible:
                    raise ValueError("An attempt references a different scene or graph lineage")
                known_attempts[key] = (lane, attempt, plan)
                if prior:
                    assessments = ledger.setdefault("feasibility", {})
                    if key not in assessments:
                        edge = next(row for row in plan["edges"] if row["edge_id"] == attempt["edge_id"])
                        assessments[key] = execution_assessment(lane, attempt, edge, path)
                    ledger.get("rejected", {}).pop(key, None)
                    continue
                edge, checks = validate_attempt(lane, attempt)
                published = publish_attempt(lane, registry, path.relative_to(lane))
                diary = read_json(published).get("new_capability")
                if diary and shared_operator_id(edge["edge_id"]) is not None:
                    ledger["diary"].append(dict(scene_id=edge["scene_id"], graph_version=plan["graph_version"],
                        edge_id=edge["edge_id"], status="accepted", skill_id=diary["skill_id"],
                        capability_version=diary["capability_version"], applies_to=diary.get("applies_to", []),
                        acceptance={"attempt":key,"sha256":digest(inside(lane,attempt["acceptance"]))}))
                elif attempt["status"] != "accepted" and shared_operator_id(edge["edge_id"]) is not None:
                    evidence = [{"id":Path(name).stem + f"-{i}", "path":str(inside(lane,name)),
                                 "sha256":digest(inside(lane,name))} for i,name in enumerate(sorted(checks))]
                    attempt_version = plan["graph_version"]
                    failure = {**attempt,"scene_id":edge["scene_id"],"graph_version":attempt_version,"evidence":evidence}
                    review = failure_review_context(graph,attempt_version,edge["edge_id"],failure,
                                                    route=[step["edge_id"] for step in plan["edges"]])
                    relative = Path("failure-review") / (path.stem + ".json")
                    write_atomic(lane / relative, review)
                    ledger["reviews"][key] = str(relative)
                ledger.setdefault("feasibility", {})[key] = execution_assessment(lane, attempt, edge, path)
                queue_feasibility_review(root, lane, plan["task"], path, plan)
                ledger["processed"][key] = current
                ledger.get("rejected", {}).pop(key, None)
            except (ValueError, KeyError, OSError, StopIteration, TypeError) as error:
                known_attempts.pop(key, None)
                ledger.setdefault("rejected", {})[key] = str(error)
            write_atomic(ledger_path, ledger)

    for key, relative in list(ledger["reviews"].items()):
        if key not in known_attempts:
            continue
        lane, attempt, plan = known_attempts[key]
        review_path = inside(lane, relative)
        decision_path = review_path.with_suffix(".decision.json")
        if not decision_path.exists() or key in ledger.get("decisions", {}):
            continue
        review = read_json(review_path)
        try:
            result = diagnose_after_failure(graph,plan["graph_version"],attempt["edge_id"],review["failure"],
                diagnose=lambda _:read_json(decision_path),
                route=[edge["edge_id"] for edge in plan["edges"]],
                revise_specification=revise_specification)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            result = dict(status="diagnosis_rejected", advance=False, error=str(error))
        write_atomic(review_path.with_suffix(".receipt.json"),result)
        if result['status'] != 'diagnosis_rejected':
            ledger.setdefault("decisions",{})[key]=result["status"]

    for lane in map(Path,lanes):
        mirror_cases(registry,lane/"experience_registry")

    def independent(entry, edge):
        key = entry["acceptance"]["attempt"]
        lane, attempt, _ = known_attempts[key]
        validate_attempt(lane,attempt)
        return (attempt["status"]=="accepted" and int(attempt["edge_id"][1:])==edge["id"]
                and digest(inside(lane,attempt["acceptance"]))==entry["acceptance"]["sha256"])

    stopped = stopped_tasks(root)
    busy = (stopped | set(active.get("active_tasks", [])) | set(active.get("accepted_tasks", []))
            | set(active.get("blocked_tasks", [])))
    accepted_attempts = [(attempt, plan) for key, (_, attempt, plan) in known_attempts.items()
                         if key in ledger["processed"] and attempt["status"] == "accepted"]
    completed_actions = set()
    for attempt, plan in accepted_attempts:
        scope = next(edge for edge in plan["edges"]
                     if edge["edge_id"] == attempt["edge_id"])
        canonical = shared_operator_id(scope.get("canonical_id", attempt["edge_id"]))
        if canonical is not None:
            completed_actions.add(canonical)
    blocked_actions = blocked_operators(active, completed_actions)
    pending = [task for task in tasks
               if task["name"] not in busy and blocked_actions.isdisjoint(
                   int(str(edge).removeprefix("E")) for edge in task["path"])]
    checked_diary = []
    for entry in ledger["diary"]:
        if (entry["graph_version"] not in compatible or shared_operator_id(entry["edge_id"]) is None
                or entry["acceptance"]["attempt"] not in known_attempts):
            continue
        revision = root / "skill-reclassifications" / (entry["capability_version"] + "-" + entry["edge_id"] + ".json")
        if revision.is_file():
            review = read_json(revision)
            if (review["capability_version"], review["edge_id"]) != (entry["capability_version"], entry["edge_id"]):
                raise ValueError("Skill applicability review does not match the accepted implementation")
            entry = dict(entry, applies_to=sorted(set(entry["applies_to"]) | set(review["applies_to"]), key=str))
        # Revisions append operators without changing any existing ID or contract.
        checked_diary.append(dict(entry, graph_version=version))
    rank_path = root/"ranking.json"
    previous = read_json(rank_path) if rank_path.exists() else None
    if previous and previous["graph_version"] != version:
        previous = None
    result = review_skill_diary(graph,version,base,checked_diary,verify_acceptance=independent,
                tasks=pending,completed_edges=completed_actions,reserved_edges=active.get("reserved_edges",[]),
                experience_edges=completed_actions,previous=previous, stopped=stopped)
    result["task_feasibility"] = feasibility_summary(root, active, ledger.get("feasibility", {}))
    write_atomic(rank_path,result)
    if result["replan_required"]:
        pending = root / "replan-requests" / (result["ranking_input_sha256"] + ".json")
        if not pending.exists():
            write_atomic(pending, result)
    write_atomic(ledger_path,ledger)
    return result


def select_pending_tasks(root, ranking, choose):
    """Record a model-assisted queue for a new ranking without changing active work."""
    root = Path(root).resolve()
    active = read_json(root / "assignments.json")
    config = read_json(root / "campaign.json")
    version = design_version(root)
    if version != ranking["graph_version"]:
        raise ValueError("Pending task selection requires the campaign graph version")
    blocked = (stopped_tasks(root) | set(active["active_tasks"]) | set(active["accepted_tasks"])
               | set(active.get("blocked_tasks", [])))
    tasks = {task["name"]: task for task in design_records(root, "candidates", "candidates.json")}
    ranked = [row for row in ranking["ranking_after"] if row["name"] not in blocked]
    labels = {row["edge_id"]: row["effective_class"] for row in ranking["action_classes"]}
    candidates = {row["name"]: {**tasks[row["name"]], "heuristic": row,
                    "classes": {edge: labels[edge] for edge in row["new_edges"]}}
                  for row in ranked}
    capacity = min(config["max_active_tasks"], len(candidates))
    brief = dict(scene_id=ranking["scene_id"], graph_version=ranking["graph_version"],
                 active_tasks=active["active_tasks"], accepted_tasks=active["accepted_tasks"],
                 blocked_tasks=active.get("blocked_tasks", []),
                 future_slots=capacity, reclassified_edges=ranking["moves"],
                 candidates=list(candidates.values()))
    result = choose(brief) if candidates else {"choices": []}
    choices = result["choices"]
    if not isinstance(choices, list) or not (int(bool(capacity)) <= len(choices) <= capacity):
        raise ValueError("Model returned an invalid number of pending tasks")
    selected = set()
    reserved = set()
    for choice in choices:
        task = choice["task"]
        if task not in candidates or task in selected or not all(
            isinstance(choice[field], str) and choice[field].strip()
            for field in ("reason", "first_step_check")
        ):
            raise ValueError("Choice must be a distinct pending task with evidence-based reasoning")
        edges = set(candidates[task]["heuristic"]["new_edges"])
        if edges & reserved:
            raise ValueError("Model choices share undeveloped edges")
        selected.add(task)
        reserved.update(edges)
    fingerprint = ranking["ranking_input_sha256"]
    if (design_version(root) != version
            or read_json(root / "ranking.json")["ranking_input_sha256"] != fingerprint):
        return None
    output = root / "model-replans" / (fingerprint + ".json")
    write_atomic(output, dict(graph_version=version,
                 ranking_input_sha256=fingerprint, choices=choices))
    return output


def review_skill_applicability(root, lane, entry, choose):
    """Ask a reviewer which original same-class actions could use a verified skill."""
    root, lane = Path(root).resolve(), Path(lane).resolve()
    lane_name, filename = entry["acceptance"]["attempt"].split("/", 1)
    if lane.name != lane_name or entry not in read_json(root / "review-status.json")["diary"]:
        raise ValueError("The skill diary does not match an accepted campaign attempt")
    attempt = read_json(inside(lane, Path("edge-attempts") / filename))
    if attempt["status"] != "accepted" or attempt["new_capability"]["capability_version"] != entry["capability_version"]:
        raise ValueError("The skill review requires the accepted implementation version")
    diary = []
    for name in attempt["evidence"]:
        path = inside(lane, name)
        if path.is_relative_to(lane / "skill-diary") and path.suffix == ".md":
            diary.append(path.read_text())
    if not diary:
        raise ValueError("Accepted attempt does not contain a readable skill diary")
    labels = design_records(root, "classes", "action-classes.json")
    source_id = int(entry["edge_id"].removeprefix("E"))
    source = next(row for row in labels if row["edge_id"] == source_id)
    candidates = [row for row in labels if row["edge_id"] != source_id and
                  (row["category"], row["detail"]) == (source["category"], source["detail"])]
    result = choose(dict(accepted_action=source, skill_id=entry["skill_id"],
                         implementation_sha256=entry["capability_version"], diary=diary,
                         same_class_actions=candidates))
    selected = result["applies_to"]
    allowed = {row["edge_id"] for row in candidates}
    if (not isinstance(selected, list) or any(type(i) is not int or i not in allowed for i in selected)
            or len(selected) != len(set(selected)) or not isinstance(result.get("reason"), str)
            or not result["reason"].strip()):
        raise ValueError("Skill reviewer returned invalid same-class applicability")
    output = root / "skill-reclassifications" / (entry["capability_version"] + "-" + entry["edge_id"] + ".json")
    write_atomic(output, dict(edge_id=entry["edge_id"], capability_version=entry["capability_version"],
                 applies_to=selected, reason=result["reason"]))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("lanes",type=Path,nargs="+")
    args=parser.parse_args()
    result=observe_campaign(args.root,args.lanes)
    print("reclassified:",len(result["moves"]),"reranked:",result["reranked"],"replan:",result["replan_required"])


if __name__=="__main__":
    main()
