"""Redesign an exhausted task using the scene's current development evidence."""

from copy import deepcopy
from pathlib import Path

from roboeden.services.prompts import render_prompt

from roboeden.stages.task_imagination.proposal.task_text import instruction
from roboeden.stages.task_imagination.infra.artifacts import digest as fingerprint
from roboeden.stages.skill_learning.campaign.versions import blocked_operators, design_snapshot, design_version, publish_design
from roboeden.stages.task_imagination.task_graph.predicates import apply_effect, declarations, expression, literals
from .progress import archived_evidence, optional
from roboeden.stages.task_imagination.proposal.revision import bind_revision_evidence
from roboeden.stages.skill_learning.edge_io import digest, inside, read_json, validate_attempt, write_atomic
from .feasibility import stopped_tasks


def redesign_request(board, run, task, trial, outcome, *, human_feedback=None, agent_review=None):
    """Reserve the affected task while a decision for this exhausted trial is pending."""
    folder = board / "task-redesign"
    root_key = fingerprint([task, run.name, str(trial.relative_to(run)), digest(trial), human_feedback, agent_review])
    dependency_file = folder / f"{root_key}.dependency.json"
    dependency = bind_revision_evidence(read_json(dependency_file)["evidence"]) if dependency_file.is_file() else []
    key = root_key if not dependency else fingerprint([root_key, [item["sha256"] for item in dependency]])
    while True:
        request = folder / f"{key}.request.json"
        response = optional(folder / f"{key}.decision.json", {})
        if response.get("status") != "waiting_for_dependency":
            break
        required = set(response["dependency"]["required_edges"])
        ranking = optional(board / "ranking.json", {})
        if not required or not required <= set(ranking.get("completed_edges", ())):
            return response
        key = fingerprint([key, sorted(required)])
    if not request.is_file():
        write_atomic(request, dict(id=key, task=task, run=str(run), base_version=design_version(board),
                                   trial=str(trial.relative_to(run)), trial_sha256=digest(trial),
                                   reason=outcome.get("observed_outcome", outcome.get("reason", "")),
                                   dependency_evidence=dependency, human_feedback=human_feedback, agent_review=agent_review))
    return response or {"status": "redesign_pending"}


def retained_witness(run, trial):
    local = trial.parent / "route-witness.json"
    original = run / "route-witness.json"
    return read_json(local if local.is_file() else original)["route"]


def verified_anchors(run, route, records):
    anchors = {route[0]["source_node"]: {"prefix": [], "checkpoint": None}}
    observations = {}
    for key, record in records.items():
        if record["run"] != run.name or record["status"] != "accepted":
            continue
        attempt = read_json(run / "edge-attempts" / Path(key).name)
        try:
            validate_attempt(run, attempt)
        except (KeyError, OSError, TypeError, ValueError):
            continue
        observation = read_json(inside(run, attempt["acceptance"]))["request"]["observation_id"]
        observations.setdefault(observation, []).append(record["edge"])
    for saved in sorted(run.glob("host*/checkpoints/*/checkpoint.json")):
        if not (saved.parent / "manifest.json").is_file():
            continue
        observation = read_json(saved).get("observation_id")
        for edge in observations.get(observation, ()):
            for index, step in enumerate(route):
                if step.get("edge_id") == edge:
                    anchors[step["target_node"]] = dict(prefix=route[:index + 1],
                                                        checkpoint=str(saved.parent.relative_to(run)))
    return anchors


def design_context(board, design, request):
    run = Path(request["run"])
    trial = inside(run, request["trial"])
    if digest(trial) != request["trial_sha256"]:
        raise ValueError("The exhausted route result changed")
    assignments = read_json(board / "assignments.json")
    records = archived_evidence(board, assignments)
    route = retained_witness(run, trial)
    anchors = verified_anchors(run, route, records)
    graph = design["graph"]
    task = next(item for item in graph["tasks"] if item["name"] == request["task"])
    candidate = next(item for item in design["candidates"] if item["name"] == request["task"])
    current_paths = {item["name"]: [action["raw_id"] for action in item["actions"]]
                     for item in design["candidates"]}
    indexed = {}
    for key, record in records.items():
        indexed.setdefault(record["task"], []).append(dict(record, evidence=key))
    alternate_progress = {}
    for entry in assignments["assigned"]:
        lane = (board / entry["run"]).resolve()
        for result in sorted((lane / "route-trials").glob("*/result.json")):
            record = read_json(result)
            alternate_progress.setdefault(entry["task"], []).append(dict(
                route=f"{lane.name}/{result.relative_to(lane)}", status=record.get("status"),
                outcome=record.get("observed_outcome", record.get("reason")), next_route=record.get("alternate_route"),
            ))
    tasks = []
    stopped = stopped_tasks(board)
    feasibility = optional(board / "ranking.json", {}).get("task_feasibility", {})
    for item in graph["tasks"]:
        name = item["name"]
        status = ("human_infeasible" if name in stopped else "accepted" if name in assignments["accepted_tasks"]
                  else "active" if name in assignments["active_tasks"] else "blocked"
                  if name in assignments.get("blocked_tasks", ()) else "pending")
        tasks.append(dict(task=name, goal=instruction(item), status=status, feasibility=feasibility.get(name),
                          paths=[dict(path=path["path_id"], method=path.get("method"), steps=[
                              {k: step[k] for k in ("index", "instruction", "completion")}
                              for step in path["atomic_steps"]]) for path in item.get("paths", ())],
                          current_path=current_paths.get(name), progress=indexed.get(name, []),
                          route_trials=alternate_progress.get(name, [])))
    nodes = {node["id"]: node for node in graph["nodes"]}
    labels = {node["label"]: node for node in graph["nodes"]}
    classes = {row["edge_id"]: row for row in design["classes"]}
    focus_objects = {obj for action in candidate["actions"] for obj in action["objects"]}
    anchor_nodes = {labels[label]["id"] for label in anchors}
    edge_catalog, exact_candidates = {}, {}
    for edge in graph["edges"]:
        number = edge["id"]
        row = classes.get(number, {})
        source, target = nodes[edge["source"]], nodes[edge["target"]]
        step = edge["step"]
        edge_catalog[number] = [source["label"], target["label"], step["instruction"],
                                row.get("category"), row.get("detail")]
        objects = set(step.get("object_ids", ()))
        if (number in current_paths[task["name"]] or edge["source"] in anchor_nodes
                or edge["target"] == candidate["terminal"] or (objects and objects <= focus_objects)):
            exact_candidates[number] = dict(precondition=edge["precondition"], effect=edge["effect"],
                                            source=source["verification_state"], target=target["verification_state"],
                                            completion=step.get("completion"), outcome=edge.get("outcome_id"),
                                            issues=edge.get("issues", ()))
    evidence = bind_revision_evidence([
        dict(id=f"trial-{i}", path=str(path), sha256=digest(path))
        for i, name in enumerate(read_json(trial)["evidence"]) if (path := inside(run, name)).is_file()
    ])
    if not evidence:
        raise ValueError("Redesign requires evidence from the exhausted trial")
    feedback = request.get("human_feedback") or {}
    attachments = bind_revision_evidence([
        dict(id=f"human-image-{i}", path=str(inside(run, item["path"])), sha256=item["sha256"])
        for i, item in enumerate(feedback.get("attachments", ()))
    ])
    evidence = [*attachments, *evidence]
    originals = []
    for path in sorted((run / "route-trials").glob("*/result.json")):
        outcome = read_json(path)
        proposal = optional(path.with_name("proposal.json"), {})
        originals.append(dict(trial=str(path.relative_to(run)), status=outcome.get("status"),
                              outcome=outcome.get("observed_outcome", outcome.get("reason")),
                              alternate=proposal.get("alternate"), evidence=outcome.get("evidence", ())))
    brief = dict(scene_id=graph["scene_id"], graph_version=design["version"], original_task=task["name"],
                 approved_terminal=labels[route[-1]["target_node"]]["verification_state"],
                 declared_start=route[0]["source_state"], previous_route=route,
                 anchors={label: dict(state=labels[label]["verification_state"], checkpoint=proof["checkpoint"])
                          for label, proof in anchors.items()},
                 original_candidate=candidate, exhausted_trials=originals, failure=read_json(trial), evidence=evidence,
                 dependency_evidence=request["dependency_evidence"], human_feedback=request.get("human_feedback"),
                 feasibility_review=request.get("agent_review"), tasks=tasks,
                 object_symbols=graph["object_symbols"], predicates=graph["unification"]["canonical_predicates"],
                 skill_diary=optional(board / "review-status.json", {}).get("diary", ()),
                 edge_catalog=edge_catalog, exact_candidate_edges=exact_candidates)
    return brief, anchors, evidence


def build_revision(design, request, response, anchors, completed, blocked):
    """Splice proposed suffixes into an append-only graph and preserve other tasks."""
    result = deepcopy(design)
    graph = result["graph"]
    candidate = next(item for item in result["candidates"] if item["name"] == request["task"])
    task = next(item for item in graph["tasks"] if item["name"] == request["task"])
    nodes = {node["id"]: node for node in graph["nodes"]}
    labels = {node["label"]: node for node in graph["nodes"]}
    edges = {edge["id"]: edge for edge in graph["edges"]}
    classes = {row["edge_id"]: row for row in result["classes"]}
    canonical = {action["raw_id"]: action["id"] for item in design["candidates"] for action in item["actions"]}
    original = candidate["path"]
    terminal = nodes[candidate["terminal"]]
    aliases = {**graph["object_symbols"], **{symbol: symbol for symbol in graph["object_symbols"].values()}}
    declared = declarations(graph["unification"]["canonical_predicates"])

    def facts(text):
        parsed = literals(text, aliases)
        if any(declared.get(predicate) != len(args) for _, predicate, args in parsed):
            raise ValueError("Route uses an undeclared predicate or incorrect arity")
        return parsed

    def state(node):
        return facts(node["verification_state"])

    def arc(source, target, edge_id=None):
        return dict(action=edge_id is not None, edge_id=edge_id, **{"from": source["id"], "to": target["id"]})

    goal = state(terminal)
    start, = (labels[label]["id"] for label, proof in anchors.items() if not proof["prefix"])
    indexed_states = {}
    for node in nodes.values():
        indexed_states.setdefault(state(node), node)
    next_node, next_edge = max(nodes) + 1, max(edges, default=-1) + 1
    alternatives, signatures, errors = [], set(), []
    previous = {tuple(item["path"]) for item in design.get("routes", {}).get(request["task"], ())}
    for proposed in response["routes"]:
        first_node, first_edge = next_node, next_edge
        try:
            label = proposed["start_node"]
            anchor = anchors[label]
            current = labels[label]
            current_facts = state(current)
            witness = [arc(labels[step["source_node"]], labels[step["target_node"]],
                           int(step["edge_id"][1:]) if step.get("edge_id") else None) for step in anchor["prefix"]]
            prefix_count = len(witness)
            steps = proposed["steps"]
            if not isinstance(steps, list) or not steps:
                raise ValueError("An alternate route needs an observable action")
            for index, step in enumerate(steps):
                if "edge_id" in step:
                    edge = edges[step["edge_id"]]
                    source, target = nodes[edge["source"]], nodes[edge["target"]]
                    if (not state(source) <= current_facts or not facts(edge["precondition"]) <= current_facts
                            or edge.get("outcome_id", "expected") != "expected" or edge.get("issues")
                            or canonical.get(edge["id"], edge["id"]) in blocked):
                        raise ValueError("Existing operator is blocked or cannot start at the proposed state")
                    if current["id"] != source["id"]:
                        witness.append(arc(current, source))
                else:
                    if any(not isinstance(step.get(key), str) or not step[key].strip()
                           for key in ("instruction", "completion", "precondition", "effect", "category", "detail")):
                        raise ValueError("A new operator needs a complete observable contract")
                    objects = step["object_ids"]
                    if not isinstance(objects, list) or not objects or not set(objects) <= graph["object_symbols"].keys():
                        raise ValueError("A new operator must bind known scene objects")
                    precondition, effect = facts(step["precondition"]), facts(step["effect"])
                    successor = apply_effect(current_facts, effect)
                    if not precondition <= current_facts or successor == current_facts:
                        raise ValueError("New operator has unsupported preconditions or no effect")
                    source = current
                    if index == len(steps) - 1 and goal <= successor:
                        target = terminal
                    elif successor in indexed_states:
                        target = indexed_states[successor]
                    else:
                        formatted = expression(successor)
                        target = dict(id=next_node, label=f"S{next_node}", state=formatted,
                                      verification_state=formatted, verification_facts=len(successor), facts=len(successor),
                                      task_ids=[task["id"]], occurrences=[], initial=False, terminal=False,
                                      additional_outcome=False, x=(source.get("x", 0) + terminal.get("x", 0)) / 2,
                                      y=(source.get("y", 0) + terminal.get("y", 0)) / 2)
                        nodes[next_node] = target
                        next_node += 1
                        indexed_states[successor] = target
                    contract = dict(step, index=prefix_count + index + 1, precondition=expression(precondition),
                                    effect=expression(effect), state_after=target["verification_state"])
                    match = next((item for item in edges.values() if item["source"] == source["id"]
                                  and item["target"] == target["id"] and item["step"]["instruction"] == step["instruction"]
                                  and facts(item["precondition"]) == precondition and facts(item["effect"]) == effect
                                  and item.get("outcome_id", "expected") == "expected" and not item.get("issues")), None)
                    if match is not None:
                        edge = match
                        if canonical.get(edge["id"], edge["id"]) in blocked:
                            raise ValueError("Redesign repeats a blocked operator")
                    else:
                        edge = dict(id=next_edge, source=source["id"], target=target["id"], task_id=task["id"],
                                    path_id=f"redesign-{request['id'][:12]}-{first_edge}", step=contract,
                                    precondition=contract["precondition"], effect=contract["effect"],
                                    outcome_id="expected", issues=[])
                        edges[next_edge] = edge
                        classes[next_edge] = dict(edge_id=next_edge, instruction=step["instruction"], objects=objects,
                                                  category=step["category"], detail=step["detail"])
                        next_edge += 1
                witness.append(arc(source, target, edge["id"]))
                current, current_facts = target, state(target)
            if not goal <= current_facts:
                raise ValueError("Redesign does not establish the original terminal predicates")
            if current["id"] != terminal["id"]:
                witness.append(arc(current, terminal))
            if (witness[0]["from"] != start or witness[-1]["to"] != terminal["id"]
                    or any(before["to"] != after["from"] for before, after in zip(witness, witness[1:]))):
                raise ValueError("Revised route does not connect the declared start and terminal")
            if any((row["from"], row["to"]) != (edges[row["edge_id"]]["source"], edges[row["edge_id"]]["target"])
                   for row in witness if row["action"]):
                raise ValueError("Revised route has an operator with mismatched endpoints")
            actions = [dict(id=canonical.get(row["edge_id"], row["edge_id"]), raw_id=row["edge_id"],
                            text=edges[row["edge_id"]]["step"]["instruction"],
                            objects=edges[row["edge_id"]]["step"].get("object_ids", []))
                       for row in witness if row["action"]]
            path = [action["id"] for action in actions]
            if tuple(path) in previous or path == original or tuple(path) in signatures:
                raise ValueError("Redesign repeats an existing route")
            signatures.add(tuple(path))
            alternatives.append(dict(path=path, actions=actions, witness=witness, checkpoint=anchor["checkpoint"],
                                     prefix_length=prefix_count))
        except (IndexError, KeyError, TypeError, ValueError) as error:
            errors.append(str(error))
            for number in range(first_edge, next_edge):
                edges.pop(number)
                classes.pop(number)
            for number in range(first_node, next_node):
                node = nodes.pop(number)
                indexed_states.pop(state(node), None)
            next_node, next_edge = first_node, first_edge
    if not alternatives:
        raise ValueError("No valid redesigned route: " + "; ".join(errors))

    frozen = {edge for item in design["candidates"] if item["name"] != request["task"] for edge in item["path"]}
    alternatives.sort(key=lambda route: (len(set(route["path"]) - frozen - completed), len(route["path"]),
                                         -route["prefix_length"]))
    selected = alternatives[0]
    candidate.update({key: selected[key] for key in ("path", "actions", "witness")})
    graph.update(nodes=list(nodes.values()), edges=list(edges.values()))
    summaries = set(graph) & {"region_graph", "merged_graph"}
    if summaries:
        from roboeden.stages.task_imagination.task_graph.build import build_region_graph

        region = build_region_graph(graph)
        graph.update({key: region for key in summaries})
    result["classes"] = list(classes.values())
    result["parent"] = design["version"]
    result["ancestors"] = [*design["ancestors"], design["version"]]
    result["version"] = fingerprint([design["version"], request["id"], response])
    result.setdefault("routes", {}).setdefault(request["task"], []).extend(alternatives)
    removed = set(original) - set(selected["path"])
    result["change"] = dict(task=request["task"], reason=response["reason"], previous_path=original,
                            retained_prefix=selected["prefix_length"],
                            impacted_tasks=[item["name"] for item in design["candidates"]
                                            if removed & set(item["path"]) and item["name"] != request["task"]],
                            needs_validation=sorted({row["edge_id"] for route in alternatives
                                                     for row in route["witness"][route["prefix_length"]:] if row["action"]}),
                            rejected_alternatives=errors)
    return result, alternatives


def redesign_task(board, request_path, choose):
    request = read_json(request_path)
    decision = request_path.with_name(f"{request['id']}.decision.json")
    if request["task"] in stopped_tasks(board):
        result = dict(status="human_infeasible", task=request["task"])
        write_atomic(decision, result)
        return result
    if decision.is_file():
        return read_json(decision)
    pending = decision.with_name(f"{request['id']}.publish.json")
    if pending.is_file():
        transaction = read_json(pending)
        current = design_snapshot(board)
        staged = transaction["design"]
        if staged["version"] in [*current["ancestors"], current["version"]] or staged["parent"] == current["version"]:
            if staged["version"] not in current["ancestors"]:
                publish_design(board, staged)
            write_atomic(decision, transaction["decision"])
            return transaction["decision"]
    design = design_snapshot(board)
    brief, anchors, evidence = design_context(board, design, request)
    validation = decision.with_name(f"{request['id']}.validation.json")
    if validation.is_file():
        brief["previous_validation"] = read_json(validation)
    answer = choose(board / "model-requests" / "task-redesign" / request["id"], render_prompt("campaign/redesign.md.j2"), brief,
                    visuals=[item for item in evidence if item.get("content_type", "").startswith("image/")])
    reason = answer["reason"]
    if not isinstance(reason, str) or not reason.strip() or not isinstance(answer["routes"], list):
        raise ValueError("Task redesign needs a reason and a list of proposed routes")
    ranking = optional(board / "ranking.json", {})
    completed = set(ranking.get("completed_edges", ranking.get("experience_edges", ())))
    if not answer["routes"]:
        dependency = answer.get("dependency") or {}
        required = dependency.get("required_edges")
        ids = {edge["id"] for edge in design["graph"]["edges"]}
        if (not all(isinstance(dependency.get(key), str) and dependency[key].strip()
                    for key in ("condition", "validation")) or not isinstance(required, list)
                or any(type(edge) is not int or edge not in ids for edge in required)
                or (required and set(required) <= completed)):
            raise ValueError("An unresolved task needs a concrete, testable dependency")
        result = dict(status="waiting_for_dependency", dependency=dependency, reason=reason)
    else:
        # Incorporate concurrent acceptances before choosing the path and publishing the new graph.
        assignments = read_json(board / "assignments.json")
        blocked = blocked_operators(assignments, completed)
        try:
            revised, routes = build_revision(design, request, answer, anchors, completed, blocked)
        except ValueError as error:
            write_atomic(validation, dict(graph_version=design["version"], reason=str(error)))
            raise
        output = dict(status="redesign_ready", version=revised["version"], routes=routes, reason=reason, request=request["id"])
        # Save a recoverable transaction before switching the shared graph pointer.
        write_atomic(pending, dict(design=revised, decision=output))
        publish_design(board, revised)
        result = output
    write_atomic(decision, result)
    return result
