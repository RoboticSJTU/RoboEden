"""Resume a blocked task along a proposed route before dispatching new work."""

from pathlib import Path
from importlib.util import find_spec
from uuid import UUID

from roboeden.services.prompts import render_prompt

from roboeden.stages.task_imagination.infra.artifacts import digest as fingerprint
from .versions import blocked_operators
from .assignment import route_contracts
from roboeden.stages.task_imagination.task_graph.predicates import parse_expression
from roboeden.stages.skill_learning.edge_io import evidence_files, inside, read_json, validate_attempt, write_atomic
from roboeden.stages.skill_learning.feedback.acceptance import REPLAY_PENDING, slot_plan, terminal_expression
from roboeden.stages.skill_learning.feedback.feasibility import human_followup, queue_feasibility_review, stopped_tasks
from roboeden.stages.skill_learning.feedback.redesign import redesign_request


def replay_choice(run, task, previous, tried):
    plan = slot_plan(dict(run=str(run), continuation=previous))
    expected = parse_expression(terminal_expression(run, plan))
    for path in sorted((run / "edge-attempts").glob("*.json"), key=lambda file: file.stat().st_mtime,
                       reverse=True):
        try:
            attempt = read_json(path)
            if attempt["status"] != "accepted":
                continue
            edge, _ = validate_attempt(run, attempt)
            if (edge["scene_id"] != plan["scene_id"] or edge["graph_version"] != plan["graph_version"]
                    or parse_expression(edge["contract"]["target_state"]) != expected):
                continue
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            continue
        relative = str(path.relative_to(run))
        key = fingerprint(["whole_task_replay", task, plan["graph_version"], plan["terminal"], relative])
        if key in tried:
            return None
        return dict(task=task, run=str(run), attempt=relative, proposal_id=key,
                    whole_task_replay=dict(previous_continuation=previous, acceptance=attempt["acceptance"]))
    return None


def continuation_choice(board, assignments, state, slot):
    """Find an untried alternate or an unanswered route review for this seat."""
    if len(assignments["active_tasks"]) >= min(3, read_json(board / "campaign.json")["max_active_tasks"]):
        return None, None
    blocked = set(assignments.get("blocked_tasks", ())) - set(assignments["active_tasks"]) - stopped_tasks(board)
    resumed = {}
    for event in state["history"]:
        if event["event"] == "resumed_alternate_route":
            resumed.setdefault(event["task"], []).append(event["proposal"])
    proposals = {}
    for path in sorted((board / "route-proposals").glob("*.json"), key=lambda file: file.stat().st_mtime,
                       reverse=True):
        proposal = read_json(path)
        if proposal.get("physical_acceptance") == "pending" and proposal.get("model", {}).get("alternate_route"):
            proposals.setdefault((proposal["task"], proposal["operator_id"], proposal["graph_version"]), []).append(proposal)
    retired = {}
    for event in reversed(state["history"]):
        task = event.get("task")
        if event["event"] == "closed" and event.get("seat") == slot["seat"] and task in blocked:
            retired.setdefault(task, event["reason"])
    if slot["task"] in blocked and slot["task"] not in retired:
        retired[slot["task"]] = slot.get("reason", "")
    latest = {entry["task"]: entry for entry in assignments["assigned"]}
    order = ([slot["task"]] if slot["task"] in retired else []) + [task for task in retired if task != slot["task"]]
    ranking_path = board / "ranking.json"
    ranking = read_json(ranking_path) if ranking_path.is_file() else {}
    done = {int(str(edge).removeprefix("E")) for edge in ranking.get("completed_edges", ())}
    reserved = set(assignments.get("reserved_edges", ())) - done
    unavailable = reserved | blocked_operators(assignments, done)
    waiting = None
    for task in order:
        entry = latest[task]
        run = (board / entry["run"]).resolve()
        if read_json(run / "gpu_lease.json")["lane"] != slot["seat"]:
            continue
        tried = set(resumed.get(task, ()))
        free_to_retry = set(entry.get("development_path", entry["path"])).isdisjoint(reserved)
        if retired[task] == REPLAY_PENDING:
            previous_id = resumed[task][-1] if tried else None
            job = replay_choice(run, task, previous_id, tried) if free_to_retry else None
            if job:
                return job, None
            waiting = waiting or "alternate_acceptance_pending"
        relative = Path(retired[task])
        if relative.parent.name != "edge-attempts" and tried:
            previous_packet = run / "route-trials" / resumed[task][-1] / "proposal.json"
            if previous_packet.is_file():
                relative = Path(read_json(previous_packet)["failed_attempt"])
        if len(relative.parts) != 2 or relative.parent.name != "edge-attempts" or relative.suffix != ".json":
            continue
        attempt_path = inside(run, relative)
        if not attempt_path.is_file():
            continue
        attempt = read_json(attempt_path)
        plan = read_json(inside(run, attempt.get("edge_plan", "edge-plan.json")))
        matching = list(proposals.get((task, attempt["edge_id"], plan["graph_version"]), ()))
        result = run / "route-trials" / (resumed[task][-1] if tried else "original") / "result.json"
        previous = result.with_name("proposal.json")
        packet = read_json(previous) if previous.is_file() else {}
        consumed = packet.get("human_feedback_request")
        human = human_followup(board, run, task, consumed=consumed)
        pending_hint = human["request"] if human and human["decision"] == "pending" else None
        if pending_hint:
            human = None
        if human and not result.is_file():
            result = attempt_path
        if tried or result.is_file():
            outcome = read_json(result) if result.is_file() else {}
            try:
                proof = evidence_files(run, outcome.get("evidence", ()), require_files=True)
            except (OSError, TypeError, ValueError):
                proof = set()
            if not proof:
                waiting = waiting or "alternate_recovery_blocked"
                continue
            statuses = {"failed", "uncertain"} if result == attempt_path else {"blocked"}
            if outcome.get("status") not in statuses:
                waiting = waiting or "alternate_acceptance_pending"
                continue
            if outcome.get("alternate_route"):
                matching.insert(0, dict(run=run.name, attempt=attempt_path.name,
                                        model=dict(alternate_route=outcome["alternate_route"])))
        options = {}
        for proposal in matching if free_to_retry else ():
            if proposal.get("run", run.name) != run.name or proposal.get("attempt", attempt_path.name) != attempt_path.name:
                continue
            key = fingerprint([task, plan["graph_version"], attempt["edge_id"], proposal["model"]["alternate_route"]])
            if key not in tried:
                options[key] = dict(proposal_id=key, proposal=proposal)
        base = dict(task=task, run=str(run), attempt=str(relative))
        if not result.is_file() and options and not human:
            return {**base, **next(iter(options.values()))}, None
        if not result.is_file() and task == slot["task"] and not human:
            review = run / "failure-review" / f"{relative.stem}.receipt.json"
            decision = review.with_name(f"{relative.stem}.decision.json")
            if review.is_file() and read_json(review).get("status") == "revision_requested":
                waiting = waiting or "waiting_for_alternate_route"
                continue
            if not review.is_file() and decision.is_file() and read_json(decision).get("choice") == "revise_specification":
                waiting = waiting or "waiting_for_alternate_route"
                continue
        if result.is_file():
            reusable = {}
            if packet.get("redesign_request"):
                prior = board / "task-redesign" / f"{packet['redesign_request']}.decision.json"
                if prior.is_file():
                    response = read_json(prior)
                    reusable = {fingerprint([response["version"], route["path"]]): route
                                for route in response.get("routes", ())}
                    reusable = {key: route for key, route in reusable.items()
                                if key not in tried and set(route["path"]).isdisjoint(unavailable)}
            agent_review = None
            remaining = []
            if not human:
                available = [dict(id=key, description=job["proposal"]["model"]["alternate_route"])
                             for key, job in options.items()]
                available.extend(dict(id=key, path=route["path"], actions=route["actions"], checkpoint=route["checkpoint"])
                                 for key, route in reusable.items())
                agent_review = queue_feasibility_review(board, run, task, result, plan, scope="route",
                                                        route_options=available, consumed_hint=consumed, pending_hint=pending_hint)
                if agent_review is None:
                    if options:
                        return {**base, **next(iter(options.values()))}, None
                    if reusable:
                        remaining = [next(iter(reusable.values()))]
                    else:
                        waiting = waiting or "feasibility_review_pending"
                        continue
                action = agent_review["action"] if agent_review else None
                if action in {"ask_human", "defer", "closed"}:
                    waiting = waiting or ("awaiting_human_hint" if pending_hint or action == "ask_human"
                                          else "waiting_for_feasibility_dependency")
                    continue
                if action == "try_alternate":
                    key = agent_review["route_id"]
                    if key in options:
                        return {**base, **options[key], "agent_review": agent_review}, None
                    remaining = [reusable[key]]
                if action == "continue_work":
                    check = agent_review["next_check"]
                    key = fingerprint([task, plan["graph_version"], attempt["edge_id"], check])
                    if not free_to_retry:
                        waiting = waiting or "redesign_waiting_for_prerequisite"
                        continue
                    if key in tried:
                        waiting = waiting or "alternate_recovery_blocked"
                        continue
                    return dict(**base, proposal_id=key, agent_review=agent_review,
                                proposal={"model": {"alternate_route": check}}), None
            if not remaining:
                response = redesign_request(board, run, task, result, outcome, human_feedback=human, agent_review=agent_review)
                if response["status"] == "waiting_for_dependency":
                    waiting = waiting or "waiting_for_feasibility_dependency"
                    continue
                if response["status"] != "redesign_ready":
                    waiting = waiting or "redesign_pending"
                    continue
                remaining = response["routes"]
            route = next((item for item in remaining if set(item["path"]).isdisjoint(unavailable)), None)
            if route is None:
                waiting = waiting or "redesign_waiting_for_prerequisite"
                continue
            key = fingerprint([response["version"], route["path"]])
            return dict(**base, proposal_id=key,
                        redesign=dict(route=route, version=response["version"], request=response["request"],
                                      reason=response["reason"], board=str(board), human_feedback_request=human["request"] if human else consumed),
                        proposal={"model": {"alternate_route": response["reason"]}}), None
    return None, waiting


def original_stage_threads(run):
    trace = read_json(run / "agent_trace/summary.json")
    desktop = [observer for observer in trace["observers"].values()
               if observer.get("source", {}).get("kind") == "desktop"]
    roots = {observer["source"]["root_thread_id"] for observer in desktop}
    local = run / ".codex/sessions"
    children = {thread for thread, info in trace["agents"].items()
                if thread not in roots and info.get("parent_thread_id") is None
                and any(local.glob(f"*/*/*/rollout-*-{thread}.jsonl"))}
    if not roots or len(children) != 1:
        raise ValueError("The original trusted root and isolated Stage 3 thread must be unambiguous")
    isolated = [observer for observer in trace["observers"].values()
                if observer.get("source", {}).get("kind") == "isolated_codex"]
    if not isolated or max(isolated, key=lambda observer: observer["observer_started_utc"])["observer_status"] != "exited":
        raise ValueError("The previous isolated Stage 3 turn has not been confirmed closed")
    if len(roots) == 1:
        root, = roots
    else:
        if any(observer.get("observer_status") not in {"turn_finished", "stopped", "exited"}
               for observer in desktop):
            raise ValueError("A competing trusted root has not been confirmed closed")
        root = max(desktop, key=lambda observer: observer["observer_started_utc"])["source"]["root_thread_id"]
    child, = children
    return str(UUID(root)), str(UUID(child))


def prepare_replay(run, job):
    replay = job["whole_task_replay"]
    plan = slot_plan(dict(run=str(run), continuation=replay["previous_continuation"]))
    terminal_state = terminal_expression(run, plan)
    folder = run / "route-trials" / job["proposal_id"]
    if "witness_path" in plan:
        witness = inside(run, plan.pop("witness_path"))
        write_atomic(folder / "edge-plan.json", plan)
        if witness.is_file():
            write_atomic(folder / "route-witness.json", read_json(witness))

    packet = folder / "proposal.json"
    if not packet.is_file():
        previous = run / "route-trials" / (replay["previous_continuation"] or "original") / "proposal.json"
        original = read_json(previous).get("failed_attempt", job["attempt"]) if previous.is_file() else job["attempt"]
        write_atomic(packet, dict(task=job["task"], scene_id=plan["scene_id"], graph_version=plan["graph_version"],
                                  terminal=plan["terminal"], terminal_state=terminal_state, failed_attempt=original,
                                  terminal_attempt=job["attempt"], **replay))
    relative = folder.relative_to(run)
    prompt = folder / "startup.md"
    prompt.write_text(render_prompt("stage3/replay.md.j2", task=job["task"], proposal=relative / "proposal.json",
                                    proposal_id=job["proposal_id"], graph_version=plan["graph_version"],
                                    terminal=plan["terminal"], result=relative / "result.json"))
    return prompt


def prepare_continuation(job):
    """Keep the accepted prefix and original goal while preparing a separate route trial."""
    run = Path(job["run"])
    root, child = original_stage_threads(run)
    if job.get("whole_task_replay"):
        return prepare_replay(run, job), root, child
    plan = read_json(run / "edge-plan.json")
    witness_path = run / "route-witness.json"
    witness = read_json(witness_path)["route"] if witness_path.is_file() else []
    terminal_state = witness[-1]["target_state"] if witness else plan["edges"][-1]["contract"]["target_state"]
    attempt = read_json(inside(run, job["attempt"]))
    attempt_plan = read_json(inside(run, attempt["edge_plan"])) if attempt.get("edge_plan") else plan
    failed_index = next(i for i, edge in enumerate(attempt_plan["edges"]) if edge["edge_id"] == attempt["edge_id"])
    original_prefix = [edge["edge_id"] for edge in attempt_plan["edges"][:failed_index]]
    checkpoint = None
    if original_prefix:
        accepted_at = set()
        for path in (run / "edge-attempts").glob("*.json"):
            prior = read_json(path)
            if prior["edge_id"] != original_prefix[-1] or prior["status"] != "accepted":
                continue
            try:
                validate_attempt(run, prior)
            except (KeyError, OSError, TypeError, ValueError):
                continue
            accepted_at.add(read_json(inside(run, prior["acceptance"]))["request"]["observation_id"])
        for saved in sorted(run.glob("host*/checkpoints/*/checkpoint.json"), key=lambda path: path.stat().st_mtime,
                            reverse=True):
            if (saved.parent / "manifest.json").is_file() and read_json(saved).get("observation_id") in accepted_at:
                checkpoint = str(saved.parent.relative_to(run))
                break
    else:
        original = run / "host/checkpoints/C0/checkpoint.json"
        if original.is_file() and (original.parent / "manifest.json").is_file():
            initial = read_json(original)
            if initial.get("checkpoint") == "C0" and initial.get("observation_id", "").endswith(":0"):
                checkpoint = str(original.parent.relative_to(run))
    folder = run / "route-trials" / job["proposal_id"]
    packet = folder / "proposal.json"
    redesign = job.get("redesign")
    scoped = None
    if redesign:
        design = read_json(Path(redesign["board"]) / "design-revisions" / redesign["version"] / "design.json")
        candidate = next(item for item in design["candidates"] if item["name"] == job["task"])
        revised = redesign["route"]
        revised_plan, witness = route_contracts(design, {**candidate, "actions": revised["actions"]},
                                               revised["witness"], reason=redesign["reason"])
        for step in witness["route"]:
            if step.get("edge_id"):
                step["contract"] = str(folder.relative_to(run) / step["contract"])
        for scope in revised_plan["edges"]:
            write_atomic(folder / "contracts" / f"{scope['edge_id']}.json", scope["contract"])
        write_atomic(folder / "edge-plan.json", revised_plan)
        write_atomic(folder / "route-witness.json", witness)
        checkpoint = revised["checkpoint"]
        original_prefix = [step["edge_id"] for step in witness["route"][:revised["prefix_length"]]
                           if step.get("edge_id")]
        source = Path(find_spec("roboeden.stages.skill_learning.edge_io").origin)
        runtime = run / "feedback_runtime/roboeden/stages/skill_learning/edge_io.py"
        runtime.parent.mkdir(parents=True, exist_ok=True)
        runtime.write_bytes(source.read_bytes())
        scoped = folder.relative_to(run) / "edge-plan.json"

    if not packet.is_file():
        write_atomic(packet, dict(task=plan["task"], scene_id=plan["scene_id"], graph_version=plan["graph_version"],
                                  original_terminal=plan["terminal"], terminal_state=terminal_state,
                                  original_prefix=original_prefix, verified_checkpoint=checkpoint,
                                  failed_attempt=job["attempt"],
                                  **({"redesign_request": redesign["request"],
                                      "human_feedback_request": redesign.get("human_feedback_request")} if redesign else {}),
                                  agent_review=job.get("agent_review"),
                                  alternate=job["proposal"]["model"]["alternate_route"]))
    prompt = folder / "startup.md"
    trial = folder.relative_to(run)
    prompt.write_text(render_prompt("stage3/alternate.md.j2", task=plan["task"], terminal=plan["terminal"],
                                    proposal=packet.relative_to(run), trial=trial, result=trial / "result.json",
                                    scoped=scoped) + "\n")
    return prompt, root, child


def reactivate(board, task, development_path=None):
    file = board / "assignments.json"
    assignments = read_json(file)
    assignments["active_tasks"] = sorted(set(assignments["active_tasks"]) | {task})
    assignments["blocked_tasks"] = [name for name in assignments.get("blocked_tasks", ()) if name != task]
    if development_path is not None:
        next(row for row in assignments["assigned"] if row["task"] == task)["development_path"] = development_path
    assignments["reserved_edges"] = sorted({edge for row in assignments["assigned"] if row["task"] in assignments["active_tasks"]
                                             for edge in row.get("development_path", row["path"])})
    write_atomic(file, assignments)
