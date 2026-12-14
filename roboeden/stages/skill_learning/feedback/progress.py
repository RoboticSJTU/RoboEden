"""Review development evidence and route unresolved problems for investigation."""

from datetime import datetime, timezone
from pathlib import Path
import time

from roboeden.stages.task_imagination.infra.artifacts import digest as fingerprint
from roboeden.stages.skill_learning.edge_io import digest, inside, read_json, write_atomic


def optional(path, default):
    return read_json(path) if path.is_file() else default


def archived_evidence(board, assignments):
    ledger = optional(board / "review-status.json", {}).get("processed", {})
    records = {}
    for job in assignments["assigned"]:
        run = (board / job["run"]).resolve()
        plan = optional(run / "edge-plan.json", {})
        for path in (run / "edge-attempts").glob("*.json"):
            key = f"{run.name}/{path.name}"
            if key not in ledger or digest(path) != ledger[key]:
                continue
            attempt = read_json(path)
            attempt_plan = read_json(inside(run, attempt["edge_plan"])) if attempt.get("edge_plan") else plan
            records[key] = dict(task=job["task"], run=run.name, edge=attempt["edge_id"],
                                graph_version=attempt_plan.get("graph_version"), status=attempt["status"],
                                observation=attempt.get("observed_outcome"),
                                controller_receipt=attempt.get("action_receipt"),
                                source_review=attempt.get("source_assessment"),
                                independent_review=attempt.get("acceptance"),
                                published_ns=path.stat().st_mtime_ns)
    return records


def controller_receipts(board, assignments):
    receipts = {}
    for job in assignments["assigned"]:
        run = (board / job["run"]).resolve()
        for path in run.glob("host*/control/logs/*/result.json"):
            try:
                result = read_json(path)
                if (result.get("action_id") != path.parent.name or not result.get("finished_at")
                        or not result.get("status")):
                    continue
                key = str(path.relative_to(run))
                receipts[f"{run.name}/{key}"] = dict(
                    task=job["task"], run=run.name, receipt=key, status=result["status"],
                    published_ns=path.stat().st_mtime_ns, steps=result.get("action_steps"),
                    outcome_unknown=result.get("command_outcome_unknown"),
                    final_observation=result.get("final_observation_id"))
            except (AttributeError, OSError, ValueError):
                continue
    return receipts


def findings(board, assignments, state, gate, records, now, interval, receipts=()):
    mode = state.get("mode")
    problems = []
    current = gate.get("current") or {}
    if state.get("dispatch_error"):
        problems.append(dict(kind="dispatch_error", evidence={"error_class": state["dispatch_error"]},
                             next_action="Inspect the dispatcher diagnostic and verify a successful observation"))
    if gate.get("poisoned"):
        problems.append(dict(kind="blocked_gpu_lease", seat=current.get("lane"), phase=current.get("phase"),
                             evidence={"lease": current, "dispatch_mode": mode},
                             next_action="Inspect the original controller outcome and idle ownership"))
    if mode in {"waiting_for_model", "no_compatible_task"} and len(assignments["active_tasks"]) < len(state["slots"]):
        ranking = optional(board / "ranking.json", {})
        problems.append(dict(kind=mode, evidence={"ranking": ranking.get("ranking_input_sha256"),
                                                    "blocked_edges": assignments.get("blocked_edges", {})},
                             next_action="Check the model queue and identify viable independent or revised routes"))
    if mode in {"waiting_for_alternate_route", "alternate_recovery_blocked", "alternate_acceptance_pending",
                "feasibility_review_pending", "awaiting_human_hint", "waiting_for_feasibility_dependency",
                "redesign_pending", "redesign_waiting_for_ranking", "redesign_waiting_for_prerequisite"}:
        problems.append(dict(kind=mode, evidence={"seats": [
            {"task": slot["task"], "seat": slot["seat"], "error": slot.get("continuation_error")}
            for slot in state["slots"] if slot["phase"] == "vacant"]},
                             next_action="Resolve the pending alternate and continue the original task"))
    closed = {}
    last_launch = {}
    for event in state["history"]:
        task = event.get("task")
        kind = event["event"]
        if kind in {"launched", "launched_resumption", "resumed_host_start", "resumed_after_verified_idle",
                    "resumed_alternate_route"}:
            last_launch[task] = datetime.fromisoformat(event["time"]).timestamp()
        elif kind == "closed" and event.get("outcome") == "blocked":
            closed[task] = event
    newest = {}
    for key, record in records.items():
        existing = newest.get(record["task"])
        if existing is None or records[existing]["published_ns"] < record["published_ns"]:
            newest[record["task"]] = key
    latest_receipt = {}
    for receipt in receipts:
        prior = latest_receipt.get(receipt["task"], {})
        if receipt["published_ns"] > prior.get("published_ns", 0):
            latest_receipt[receipt["task"]] = receipt
    for slot in state["slots"]:
        task = slot["task"]
        key = newest.get(task)
        trial = records.get(key, {})
        receipt = latest_receipt.get(task, {})
        signed = last_launch.get(task, float(slot["deadline"]) - 90)
        last_evidence = max(signed * 1e9, trial.get("published_ns", 0), receipt.get("published_ns", 0))
        if slot["phase"] != "vacant" and now - last_evidence >= interval * 1e9:
            problems.append(dict(kind="no_recent_validated_evidence", task=task, run=Path(slot["run"]).name,
                                 evidence={"latest_attempt": key, "last_observation": trial.get("observation"),
                                           "latest_controller_receipt": receipt.get("receipt"),
                                           "lease": current if current.get("lane") == slot["seat"] else None},
                                 next_action="Inspect the active attempt, source state, and actual blocker"))
    for task, event in closed.items():
        if task not in assignments.get("blocked_tasks", []):
            continue
        key = newest.get(task)
        trial = records.get(key, {})
        problems.append(dict(kind="task_route_blocked", task=task, run=trial.get("run"),
                             evidence={"latest_attempt": key, "last_observation": trial.get("observation"),
                                       "dispatch_reason": event.get("reason")},
                             next_action="Find the earliest failing step and use its verified predecessor"))
    return problems


def resolved_with_evidence(previous, problems, accepted, trial_findings):
    def identity(problem):
        return problem["kind"], problem.get("task"), problem.get("seat"), problem.get("phase")

    current = {identity(problem) for problem in problems}
    accepted_by_task = {attempt["task"]: attempt["evidence"] for attempt in accepted}
    new_controller_evidence = next((attempt["evidence"] for attempt in [*accepted, *trial_findings]
                                    if attempt["controller_receipt"]), None)
    resolved = []
    for problem in previous.get("blockers", []):
        if identity(problem) in current:
            continue
        proof = (new_controller_evidence if problem["kind"] == "blocked_gpu_lease"
                 else accepted_by_task.get(problem.get("task")))
        if proof:
            resolved.append(dict(problem=problem, evidence=proof))
        elif problem.get("task") or problem["kind"] == "blocked_gpu_lease":
            problems.append({**problem, "recovery": "awaiting_direct_verification"})
    return resolved


def review_progress(board, state, gate, *, interval=600, now=None):
    """Record separate evidence for acceptance, diagnostics, and operational activity."""
    now = time.time_ns() if now is None else now
    path = board / "progress-review.json"
    previous = optional(path, {})
    if now - previous.get("checked_ns", 0) < interval * 1e9:
        return None
    assignments = read_json(board / "assignments.json")
    records = archived_evidence(board, assignments)
    receipts = controller_receipts(board, assignments)
    tasks = assignments["accepted_tasks"]
    new_keys = records.keys() - set(previous.get("seen_attempts", ()))
    keys = sorted(records, key=lambda key: (records[key]["published_ns"], key))
    accepted, trial_findings, verified = [], [], set()
    for key in keys:
        attempt = records[key]
        identity = attempt["task"], attempt["graph_version"], attempt["edge"]
        if key in new_keys:
            report = dict(evidence=key, **attempt)
            if attempt["status"] == "accepted" and identity not in verified:
                accepted.append(report)
            else:
                trial_findings.append(report)
        if attempt["status"] == "accepted":
            verified.add(identity)
    new_tasks = sorted(set(tasks) - set(previous.get("accepted_tasks", ())))
    if "seen_controller_receipts" in previous:
        old_receipts = set(previous["seen_controller_receipts"])
    else:
        old_receipts = {key for key, receipt in receipts.items()
                        if receipt["published_ns"] <= previous.get("checked_ns", now)}
    new_receipts = sorted(receipts.keys() - old_receipts, key=lambda key: (receipts[key]["published_ns"], key))
    problems = findings(board, assignments, state, gate, records, now, interval, receipts.values())
    resolved = resolved_with_evidence(previous, problems, accepted, trial_findings)
    review = dict(checked_ns=now, checked_at=datetime.fromtimestamp(now / 1e9, timezone.utc).isoformat(),
                  baseline=not previous, seen_attempts=sorted(records), accepted_tasks=tasks,
                  seen_controller_receipts=sorted(receipts),
                  new_controller_receipts=[receipts[key] for key in new_receipts] if previous else [],
                  new_edge_acceptance=accepted if previous else [], new_task_acceptance=new_tasks if previous else [],
                  trial_findings=trial_findings if previous else [], blockers=problems, verified_recoveries=resolved,
                  active_tasks=assignments["active_tasks"], dispatch_mode=state.get("mode"))
    if problems:
        request_id = fingerprint(problems)
        review["blocker_review_id"] = request_id
        request = board / "blocker-reviews" / f"{request_id}.request.json"
        if not request.is_file():
            write_atomic(request, dict(review_id=request_id, blockers=problems, scene_id=read_json(board / "campaign.json")["scene_id"],
                                       checked_at=review["checked_at"]))
    write_atomic(board / "progress-reviews" / f"{now}.json", review)
    write_atomic(path, review)
    return review


def publish_blocker_review(board, request, choose):
    """Publish an evidence-linked next experiment for the current coordinator."""
    case = read_json(request)
    result = choose(case)
    actions = result["actions"]
    allowed = {"inspect_runtime", "retry_safe_boundary", "inspect_state", "repair_skill", "review_predecessor",
               "propose_alternate_route", "replan_independent_work", "escalate_external_dependency"}
    indexes = [item["blocker"] for item in actions]
    if any(type(index) is not int for index in indexes) or sorted(indexes) != list(range(len(case["blockers"]))):
        raise ValueError("Blocker review must cover each observed problem once")
    for item in actions:
        if item["action"] not in allowed or not all(isinstance(item.get(key), str) and item[key].strip()
                                                   for key in ("reason", "next_check", "success_evidence")):
            raise ValueError("Blocker review needs a scoped experiment and observable recovery evidence")
    assignments = read_json(board / "assignments.json")
    active_runs = {job["task"]: (board / job["run"]).resolve() for job in assignments["assigned"]
                   if job["task"] in assignments["active_tasks"]}
    followups = {}
    for item in actions:
        blocker = case["blockers"][item["blocker"]]
        run = active_runs.get(blocker.get("task"))
        if run and run.name == blocker.get("run"):
            followups.setdefault(run, []).append(dict(problem=blocker, next_experiment=item))
    for run, items in followups.items():
        write_atomic(run / "development-reviews" / f"{case['review_id']}.json",
                     dict(status="awaiting_execution_and_verification", findings=items))
    destination = request.with_name(request.name.replace(".request.json", ".decision.json"))
    write_atomic(destination, dict(review_id=case["review_id"], status="awaiting_execution_and_verification", actions=actions))
    return destination
