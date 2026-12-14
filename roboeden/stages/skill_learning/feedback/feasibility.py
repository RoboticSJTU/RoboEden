"""Track physical feasibility and preserve evidence for human decisions."""

import argparse
from hashlib import sha256
from pathlib import Path

from roboeden.services.prompts import render_prompt

from roboeden.stages.task_imagination.infra.artifacts import digest as fingerprint
from roboeden.stages.task_imagination.proposal.revision import bind_revision_evidence
from roboeden.stages.skill_learning.edge_io import digest, evidence_files, inside, read_json, write_atomic


def execution_assessment(lane, attempt, edge, path):
    receipt = attempt.get("action_receipt")
    action = read_json(inside(lane, receipt)) if receipt else {}
    motions = action.get("executions", ())
    moved = any(row.get("completed_steps", 0) > 0 and not row.get("command_outcome_unknown")
                for row in motions)
    source = attempt.get("source_assessment")
    observation = read_json(inside(lane, source)) if source else {}
    source_fail = observation.get("result", {}).get("verdict") == "fail"
    if attempt["status"] == "accepted":
        verdict = "verified_edge"
    elif attempt["status"] == "failed" and moved:
        verdict = "physical_failure"
    elif attempt["status"] == "failed" and source_fail:
        verdict = "source_predicate_failed"
    else:
        verdict = "unresolved"
    return dict(edge=edge.get("canonical_id", edge["edge_id"]), edge_id=edge["edge_id"], verdict=verdict, run=str(lane),
                observed=attempt.get("observed_outcome"), attempt=str(path.relative_to(lane)),
                observation=action.get("action_id") or observation.get("request", {}).get("observation_id"),
                receipt=receipt or source, assessment=attempt.get("acceptance"), published_ns=path.stat().st_mtime_ns)


def human_requests(board):
    folder = board / "human-hints"
    for path in sorted(folder.glob("*.request.json")):
        request = read_json(path)
        reply = folder / f"{request['id']}.reply.json"
        yield request, read_json(reply) if reply.is_file() else None


def stopped_tasks(board):
    return {request["task"] for request, reply in human_requests(board)
            if reply and reply["decision"] == "infeasible"}


def feasibility_summary(board, assignments, assessments):
    runs = {(board / row["run"]).resolve(): row["task"] for row in assignments.get("assigned", ())}
    latest = {}
    for row in assessments.values():
        task = runs.get(Path(row["run"]))
        if task and row["published_ns"] > latest.get(task, {}).get("published_ns", 0):
            latest[task] = row
    requests = {}
    for request, reply in human_requests(board):
        name = request["task"]
        if request["published_ns"] > requests.get(name, ({"published_ns": 0}, None))[0]["published_ns"]:
            requests[name] = request, reply
    tasks = {}
    for task in sorted(set(runs.values())):
        evidence = latest.get(task)
        request, reply = requests.get(task, (None, None))
        if task in assignments.get("accepted_tasks", ()):
            status = "verified_feasible"
        elif reply and reply["decision"] == "infeasible":
            status = "human_infeasible"
        elif request and not reply:
            status = "awaiting_human_hint"
        elif evidence and evidence["verdict"] in {"physical_failure", "source_predicate_failed"}:
            status = "unverified_with_blocker"
        else:
            status = "unverified"
        tasks[task] = dict(status=status, latest_execution=evidence, human_request=request["id"] if request else None)
    return tasks


def queue_feasibility_review(board, run, task, source, plan, *, scope="attempt", route_options=(),
                             consumed_hint=None, pending_hint=None):
    relative = str(source.relative_to(run))
    sha256 = digest(source)
    options = list(route_options)
    identifier = fingerprint([task, run.name, scope, relative, sha256, options, consumed_hint, pending_hint])
    folder = board / "feasibility-reviews"
    request = folder / f"{identifier}.request.json"
    if not request.is_file():
        write_atomic(request, dict(id=identifier, task=task, title=plan.get("goal", task), goal=plan.get("terminal"),
                                   graph_version=plan["graph_version"], run=str(run), source=relative, sha256=sha256,
                                   review_scope=scope, route_options=options, consumed_hint=consumed_hint,
                                   pending_human_hint=pending_hint,
                                   published_ns=source.stat().st_mtime_ns))
    decision = folder / f"{identifier}.decision.json"
    return read_json(decision) if decision.is_file() else None


def pending_feasibility_review(board):
    requests = (path for path in (board / "feasibility-reviews").glob("*.request.json")
                if not path.with_name(path.name.replace(".request.json", ".decision.json")).is_file())
    priority = {"human_reply": 0, "route": 1, "attempt": 2}
    return min(requests, key=lambda path: (priority[read_json(path)["review_scope"]], path.stat().st_mtime_ns), default=None)


def feasibility_context(board, request):
    run = Path(request["run"])
    path = inside(run, request["source"])
    if digest(path) != request["sha256"]:
        raise ValueError("The execution result changed after review was requested")
    execution = read_json(path)
    review = board / "review-status.json"
    assessments = read_json(review).get("feasibility", {}).values() if review.is_file() else ()
    trials = sorted((row for row in assessments if Path(row["run"]) == run), key=lambda row: row["published_ns"])
    routes = []
    for result in sorted((run / "route-trials").glob("*/result.json")):
        outcome = read_json(result)
        proposal = result.with_name("proposal.json")
        routes.append(dict(path=str(result.relative_to(run)), status=outcome.get("status"),
                           outcome=outcome.get("observed_outcome") or outcome.get("reason"),
                           evidence=outcome.get("evidence", []),
                           experiment=read_json(proposal).get("alternate") if proposal.is_file() else None))
    human = [reply for item, reply in human_requests(board) if item["task"] == request["task"] and reply]
    attachments = [attachment for item, reply in human_requests(board)
                   if item["run"] == str(run) and reply for attachment in reply.get("attachments", ())]
    for item in attachments:
        if digest(inside(run, item["path"])) != item["sha256"]:
            raise ValueError("The human attachment changed after submission")
    names = [request["source"], *(item["path"] for item in attachments), *(execution.get("evidence") or ())]
    names = [file for name in names for file in sorted(evidence_files(run, [name]))]
    names.extend(execution[key] for key in ("action_receipt", "source_assessment", "acceptance") if execution.get(key))
    # Include preceding primary receipts without duplicating the entire archive and its images.
    for row in reversed(trials):
        if row["verdict"] != "verified_edge" or row.get("edge_id", row["edge"]) == execution.get("edge_id"):
            names.extend(row[key] for key in ("attempt", "receipt", "assessment") if row.get(key))
    names.extend(row["path"] for row in reversed(routes))
    proof = []
    images = 0
    for name in dict.fromkeys(names):
        file = inside(run, name)
        if not file.is_file() or file.suffix.lower() not in {".json", ".jpg", ".jpeg", ".png", ".webp", ".md"}:
            continue
        if file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            if images == 6:
                continue
            images += 1
        proof.append(dict(id=f"proof-{len(proof)}", path=str(file), sha256=digest(file)))
        if len(proof) == 24:
            break
    attached = bind_revision_evidence(proof)
    witness_path = path.parent / "route-witness.json"
    if not witness_path.is_file():
        witness_path = run / "route-witness.json"
    witness = read_json(witness_path).get("route", []) if witness_path.is_file() else []
    brief = dict(**request, execution=execution, assigned_route=witness,
                 prior_trials=trials, prior_routes=routes, evidence=attached,
                 human_feedback=human)
    return brief, attached


def human_followup(board, run, task, *, consumed=None):
    used = {read_json(packet).get("human_feedback_request")
            for packet in (run / "route-trials").glob("*/proposal.json") if packet.with_name("result.json").is_file()}
    used.add(consumed)
    current = [(request, reply) for request, reply in human_requests(board)
               if request["task"] == task and request["run"] == str(run) and request["id"] not in used]
    if not current:
        return None
    request, reply = max(current, key=lambda pair: pair[0]["published_ns"])
    return reply or {"decision": "pending", "request": request["id"]}


def review_feasibility(board, request_path, choose):
    request = read_json(request_path)
    folder = request_path.parent
    decision_path = folder / f"{request['id']}.decision.json"
    run = Path(request["run"])
    source = inside(run, request["source"])
    if not source.is_file() or digest(source) != request["sha256"]:
        value = dict(action="closed", request=request["id"], superseded=True)
        write_atomic(decision_path, value)
        return value
    assignments = read_json(board / "assignments.json")
    if request["task"] in set(assignments.get("accepted_tasks", ())) | stopped_tasks(board):
        value = dict(action="closed", request=request["id"])
        write_atomic(decision_path, value)
        return value
    brief, evidence = feasibility_context(board, request)
    human = human_followup(board, run, request["task"], consumed=request.get("consumed_hint"))
    if human and human["decision"] == "pending":
        brief["pending_human_hint"] = human["request"]
    validation = folder / f"{request['id']}.validation.json"
    previous = read_json(validation) if validation.is_file() else None
    directory = board / "model-requests" / "feasibility" / request["id"]
    if previous:
        brief["previous_validation"] = previous
    answer = choose(directory / fingerprint(brief), render_prompt("campaign/feasibility.md.j2"), brief,
                    visuals=[item for item in evidence if item["content_type"].startswith("image/")])
    if not isinstance(answer, dict):
        write_atomic(validation, dict(error="The reviewer must return a JSON object", response=answer))
        raise ValueError("The reviewer must return a JSON object")
    action = answer.get("action")
    cited = answer.get("evidence_ids")
    sources = {item["id"]: item for item in evidence}
    required = {"continue_work": ("next_check", "success_evidence"), "try_alternate": ("next_check", "success_evidence"),
                "defer": ("next_check", "success_evidence"),
                "redesign": (), "ask_human": ("question",)}
    error = None
    if (not isinstance(action, str) or action not in required or not isinstance(cited, list) or not cited
            or any(not isinstance(key, str) or key not in sources for key in cited)
            or not all(isinstance(answer.get(key), str) and answer[key].strip() for key in ("reason", *required[action]))):
        error = "Feasibility decision requires a concrete next action and cited evidence"
    elif action == "try_alternate" and not any(answer.get("route_id") == route["id"] for route in request["route_options"]):
        error = "The selected route was not available for this decision"
    elif action == "ask_human" and brief.get("pending_human_hint"):
        error = "A human question is already pending. Select independent work or identify its exact dependency."
    if error:
        write_atomic(validation, dict(error=error, response=answer, checked_ns=source.stat().st_mtime_ns))
        raise ValueError(error)
    ledger = board / "review-status.json"
    latest = read_json(ledger).get("feasibility", {}).values() if ledger.is_file() else ()
    assignments = read_json(board / "assignments.json")
    if (digest(source) != request["sha256"] or request["task"] in assignments.get("accepted_tasks", ())
            or request["task"] in stopped_tasks(board) or (request["review_scope"] == "attempt" and any(
                row["run"] == str(run) and row["published_ns"] > request["published_ns"] for row in latest))):
        value = {**answer, "request": request["id"], "superseded": True}
        write_atomic(decision_path, value)
        return value
    value = {**answer, "request": request["id"], "published_ns": request["published_ns"]}
    if action == "ask_human" and not human_followup(board, run, request["task"], consumed=request.get("consumed_hint")):
        paths = [sources[key] for key in dict.fromkeys([*cited, "proof-0"])]
        attachments = []
        snapshot = run / "feasibility-feedback" / "evidence" / request["id"]
        snapshot.mkdir(parents=True, exist_ok=True)
        for item in paths:
            original = Path(item["path"])
            content = original.read_bytes()
            if sha256(content).hexdigest() != item["sha256"]:
                raise ValueError("An attachment changed while the reviewer was deciding")
            saved = snapshot / f"{item['id']}-{original.name}"
            saved.write_bytes(content)
            attachments.append(dict(path=str(saved.relative_to(run)), source=str(original.relative_to(run)),
                                    sha256=item["sha256"]))
        write_atomic(board / "human-hints" / f"{request['id']}.request.json", dict(
            **request, observed_blocker=answer["reason"], question=answer["question"],
            evidence=attachments))
    feedback = run / "feasibility-feedback" / "latest.json"
    if not feedback.is_file() or read_json(feedback)["published_ns"] <= request["published_ns"]:
        write_atomic(feedback, value)
    write_atomic(decision_path, value)
    return value


def record_reply(board, request_id, decision, feedback, *, image=None):
    folder = board / "human-hints"
    if decision not in {"hint", "infeasible"} or (not feedback.strip() and not (decision == "hint" and image)):
        raise ValueError("A human hint or a reason for infeasibility is required")
    if len(request_id) != 64 or any(character not in "0123456789abcdef" for character in request_id):
        raise ValueError("Invalid request ID")
    request = read_json(folder / f"{request_id}.request.json")
    if request["id"] != request_id:
        raise ValueError("The request identity changed")
    run = Path(request["run"])
    if any(digest(inside(run, item["path"])) != item["sha256"] for item in request["evidence"]):
        raise ValueError("The evidence for this request changed")
    path = folder / f"{request_id}.reply.json"
    value = dict(request=request_id, task=request["task"], decision=decision, feedback=feedback.strip())
    if image:
        suffix, content = image
        if suffix not in {".png", ".jpg", ".webp"} or not content:
            raise ValueError("Human feedback requires a supported image")
        image_hash = sha256(content).hexdigest()
        name = f"feasibility-feedback/human-replies/{request_id}/attachment-{image_hash}{suffix}"
        value["attachments"] = [dict(path=name, sha256=image_hash)]
    if path.is_file():
        if read_json(path) != value:
            raise ValueError("A reply has already been recorded")
    if image:
        destination = inside(run, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(destination)
        if digest(destination) != image_hash:
            raise ValueError("The human attachment changed")
    if not path.is_file():
        write_atomic(path, value)
    latest = run / "feasibility-feedback" / "latest.json"
    stamp = path.stat().st_mtime_ns
    if not latest.is_file() or read_json(latest)["published_ns"] < stamp:
        action = "human_hint_received" if decision == "hint" else "human_infeasible"
        state = dict(action=action, request=request_id, human_feedback=value["feedback"], published_ns=stamp)
        if image:
            state["human_attachments"] = value["attachments"]
        write_atomic(latest, state)
    if decision == "hint":
        packet = run / "feasibility-feedback" / "human-replies" / f"{request_id}.json"
        if not packet.exists():
            write_atomic(packet, dict(status="hint_received", human_feedback=value,
                                      evidence=[item["path"] for item in [*value.get("attachments", ()), *request["evidence"]]]))
        queue_feasibility_review(board, run, request["task"], packet, read_json(run / "edge-plan.json"),
                                 scope="human_reply", consumed_hint=request_id)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("request")
    response = parser.add_mutually_exclusive_group(required=True)
    response.add_argument("--hint")
    response.add_argument("--infeasible")
    args = parser.parse_args()
    decision = "hint" if args.hint is not None else "infeasible"
    reply = record_reply(args.board.resolve(), args.request, decision,
                         args.hint if args.hint is not None else args.infeasible)
    print(reply["task"], reply["decision"])


if __name__ == "__main__":
    main()
