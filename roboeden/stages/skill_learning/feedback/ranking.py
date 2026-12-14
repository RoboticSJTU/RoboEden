"""Review actual development evidence before changing the pending task order."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction

from roboeden.stages.task_imagination.infra.artifacts import digest


def _edge_id(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.startswith("E") and value[1:].isdecimal():
        return int(value[1:])
    raise ValueError(f"Invalid edge ID: {value!r}")


def _class(row):
    return tuple(row.get("effective_class", (row["category"], row["detail"])))


def _index(graph):
    return {_edge_id(row["id"]): row for row in graph["edges"]}


def rank_tasks(tasks, action_classes, *, completed_edges=(), reserved_edges=(),
               experience_edges=()):
    """Score unreserved pending paths by distinct downstream same-class edges."""
    labels = {_edge_id(row["edge_id"]): _class(row) for row in action_classes}
    done = set(map(_edge_id, completed_edges))
    reserved = set(map(_edge_id, reserved_edges)) - done
    experiences = Counter(labels[edge] for edge in set(map(_edge_id, experience_edges)))
    remaining = [(task, set(map(_edge_id, task["path"])) - done) for task in tasks]
    universe = set().union(*(edges for _, edges in remaining)) - reserved
    frequencies = Counter(labels[edge] for edge in universe)
    ranked = []
    for task, edges in remaining:
        if edges & reserved:
            continue
        classes = Counter(labels[edge] for edge in edges)
        gain = sum(
            (frequencies[label] - count)
            * sum((Fraction(1, experiences[label] + j) for j in range(1, count + 1)), Fraction(0))
            for label, count in classes.items()
        )
        score = gain / max(1, len(edges))
        row = dict(name=task["name"], terminal=task["terminal"], new_edges=sorted(edges),
                   new_count=len(edges), score=float(score))
        ranked.append((-score, len(edges), task["terminal"], task["name"], row))
    ranked.sort(key=lambda item: item[:4])
    return [dict(item[-1], rank=rank) for rank, item in enumerate(ranked, 1)]


def _ranking_fingerprint(tasks, action_classes, *, completed_edges, reserved_edges,
                         experience_edges):
    labels = {_edge_id(row["edge_id"]): _class(row) for row in action_classes}
    completed = set(completed_edges)
    paths = sorted((task["name"], task["terminal"], sorted(set(map(_edge_id, task["path"])) - completed))
                   for task in tasks)
    pending = set().union(*(set(path) for _, _, path in paths))
    reserved = pending & set(reserved_edges)
    active_classes = {labels[edge] for edge in pending - reserved}
    experiences = Counter(labels[edge] for edge in experience_edges if labels[edge] in active_classes)
    return digest(dict(paths=paths, reserved=sorted(reserved),
                       classes=[(edge, labels[edge]) for edge in sorted(pending - reserved)],
                       experiences=sorted(experiences.items())))


def _reclassify(graph, graph_version, action_classes, diary, verify_acceptance):
    edges = _index(graph)
    rows = {}
    for row in action_classes:
        edge_id = _edge_id(row["edge_id"])
        if edge_id not in edges or edge_id in rows:
            raise ValueError(f"Unknown or duplicate class edge E{edge_id}")
        if not all(isinstance(row[key], str) and row[key].strip() for key in ("category", "detail")):
            raise ValueError(f"Missing action classification for E{edge_id}")
        rows[edge_id] = {**deepcopy(row), "edge_id": edge_id,
                         "effective_class": [row["category"], row["detail"]]}

    accepted = set()
    applied = set()
    for entry in diary:
        if (entry["scene_id"] != graph["scene_id"] or entry["graph_version"] != graph_version
                or entry["status"] != "accepted"):
            continue
        edge_id = _edge_id(entry["edge_id"])
        if edge_id not in rows:
            raise ValueError(f"Accepted diary references unclassified edge E{edge_id}")
        skill = entry["skill_id"]
        revision = entry["capability_version"]
        if not all(isinstance(value, str) and value.strip() for value in (skill, revision)):
            raise ValueError("Accepted diary requires a skill ID and capability version")
        affected = set(map(_edge_id, entry.get("applies_to", ()))) | {edge_id}
        base = (rows[edge_id]["category"], rows[edge_id]["detail"])
        for other in affected:
            if other not in rows or (rows[other]["category"], rows[other]["detail"]) != base:
                raise ValueError(f"Skill applicability crosses the bound action class at E{other}")
        key = (edge_id, skill, revision, tuple(sorted(affected)), digest(entry["acceptance"]))
        if key in applied or verify_acceptance(deepcopy(entry), deepcopy(edges[edge_id])) is not True:
            continue

        accepted.add(edge_id)
        applied.add(key)
        # The last independently verified record for a candidate class takes precedence.
        for other in affected:
            rows[other]["effective_class"] = [*base, skill, revision]
    return list(rows.values()), accepted


def review_skill_diary(graph, graph_version, action_classes, diary, *, verify_acceptance,
                       tasks=(), completed_edges=(), reserved_edges=(), experience_edges=(),
                       previous=None, stopped=()):
    """Reclassify immutable graph edges and decide whether the task order changed.

    Each accepted diary entry binds scene_id, graph_version, concrete edge_id,
    skill_id and capability_version to an acceptance receipt. The caller
    independently verifies that receipt. Optional applies_to IDs are candidate
    transfers within the original action class. Only the actual tested edge
    contributes an available experience. Input classes stay unchanged.
    """
    if not isinstance(graph_version, str) or not graph_version.strip():
        raise ValueError("Graph version is required for skill diary review")
    if previous is not None and (
        previous["scene_id"] != graph["scene_id"] or previous["graph_version"] != graph_version
    ):
        raise ValueError("Prior ranking belongs to a different graph")
    tasks = list(tasks)
    options = dict(completed_edges=sorted(set(map(_edge_id, completed_edges))),
                   reserved_edges=sorted(set(map(_edge_id, reserved_edges))))
    prior_experiences = sorted(set(map(_edge_id, experience_edges)))
    updated, accepted = _reclassify(graph, graph_version, action_classes, diary, verify_acceptance)
    old_classes = previous["action_classes"] if previous is not None else action_classes
    prior = {_edge_id(row["edge_id"]): _class(row) for row in old_classes}
    moves = [
        dict(edge_id=row["edge_id"], before=list(prior[row["edge_id"]]), after=list(_class(row)))
        for row in updated if prior[row["edge_id"]] != _class(row)
    ]
    available = sorted(set(prior_experiences) | accepted)
    inputs = dict(tasks=tasks, action_classes=updated, experience_edges=available, **options)
    initial_inputs = dict(tasks=tasks, action_classes=action_classes,
                          experience_edges=prior_experiences, **options)
    disposition = sorted(stopped)
    previous_stopped = previous.get("stopped_tasks", []) if previous is not None else []
    fingerprint = digest([graph_version, _ranking_fingerprint(**inputs), disposition])
    prior_fingerprint = (previous["ranking_input_sha256"] if previous is not None
                         else digest([graph_version, _ranking_fingerprint(**initial_inputs), disposition]))
    if previous is not None:
        before = previous["ranking_after"]
    else:
        before = rank_tasks(**initial_inputs)
    reranked = fingerprint != prior_fingerprint
    after = rank_tasks(**inputs) if reranked else before
    return dict(scene_id=graph["scene_id"], graph_version=graph_version, completed_edges=options["completed_edges"],
                stopped_tasks=disposition,
                action_classes=updated, moves=moves, accepted_experiences=sorted(accepted),
                experience_edges=available, ranking_input_sha256=fingerprint,
                ranking_before=deepcopy(before), ranking_after=deepcopy(after), reranked=reranked,
                replan_required=(disposition != previous_stopped
                                 or [row["name"] for row in before] != [row["name"] for row in after]))


def failure_review_context(graph, graph_version, edge_id, failure, *, route=None):
    """Collect actual failure data, the failed edge and its graph predecessors."""
    edges = _index(graph)
    nodes = {row["id"]: row for row in graph["nodes"]}
    edge_id = _edge_id(edge_id)
    edge = edges[edge_id]
    if (failure["scene_id"] != graph["scene_id"] or failure["graph_version"] != graph_version
            or _edge_id(failure["edge_id"]) != edge_id):
        raise ValueError("Failure receipt does not match the graph edge")
    if (not isinstance(failure["status"], str) or not failure["status"].strip()
            or failure["status"] in {"accepted", "completed", "passed", "awaiting_vlm_acceptance"}
            or failure.get("advance") is True):
        raise ValueError("Expected an unsuccessful physical attempt or validation")
    if route is None:
        same_path = [
            candidate for candidate in edges.values()
            if candidate["task_id"] == edge["task_id"] and candidate["path_id"] == edge["path_id"]
            and candidate.get("outcome_id", "expected") == "expected"
            and candidate["step"]["index"] < edge["step"]["index"]
        ]
        before = sorted(same_path, key=lambda item: item["step"]["index"])
    else:
        route_ids = list(map(_edge_id, route))
        if route_ids.count(edge_id) != 1 or any(item not in edges for item in route_ids):
            raise ValueError("The supplied graph route must include the failed edge exactly once")
        before = [edges[item] for item in route_ids[:route_ids.index(edge_id)]]

    def state(node_id):
        row = nodes[node_id]
        return row["verification_state"] if "verification_state" in row else row["state"]

    def context(candidate):
        return dict(
            edge_id=candidate["id"], path_id=candidate["path_id"], task_id=candidate["task_id"],
            source_node=candidate["source"], target_node=candidate["target"],
            source_state=state(candidate["source"]), target_state=state(candidate["target"]),
            instruction=candidate["step"]["instruction"], precondition=candidate["precondition"],
            effect=candidate["effect"],
        )

    incoming = [context(candidate) for candidate in edges.values()
                if candidate["id"] != edge["id"] and candidate["target"] == edge["source"]]
    return dict(scene_id=graph["scene_id"], graph_version=graph_version, failed_edge=context(edge),
                preceding_edges=[context(candidate) for candidate in before],
                incoming_predecessors=incoming, failure=deepcopy(failure))


def diagnose_after_failure(graph, graph_version, edge_id, failure, *, diagnose,
                           route=None, revise_specification=None):
    """Review every failed edge and optionally request an immutable graph revision."""
    from roboeden.stages.skill_learning.seed.task_planner.development_coordinator import (
        evidence_index, specification_request, validate_decision, validate_specification_proposal,
    )

    context = failure_review_context(graph, graph_version, edge_id, failure, route=route)
    evidence = evidence_index(failure["evidence"])
    edge = context["failed_edge"]
    contract = dict(scene_id=graph["scene_id"], operator_id=f"E{edge['edge_id']}",
                    source_node=edge["source_node"], target_node=edge["target_node"],
                    instruction=edge["instruction"], precondition=edge["source_state"],
                    target_state=edge["target_state"])
    experiment = dict(choice="revise_specification", graph_version=graph_version)
    experiments = {"revise_specification": experiment}
    for choice in ("observe", "diagnose", "repair_current", "revise_predecessor"):
        experiments[choice] = dict(choice=choice)
    if "predecessor_checkpoint" in failure:
        experiments["revise_predecessor"]["checkpoint"] = deepcopy(failure["predecessor_checkpoint"])
    decision = validate_decision(diagnose(dict(context, contract=deepcopy(contract),
                                               experiments=deepcopy(experiments))),
                                 contract, evidence, experiments)
    result = dict(status="reviewed", context=context, decision=decision, advance=False)
    if decision["choice"] == "revise_specification":
        request = specification_request(contract, decision, evidence, experiment)
        result.update(status="revision_requested", revision_request=request)
        if revise_specification is not None:
            # Evidence must remain trustworthy after diagnosis and before revision.
            evidence_index(request["evidence"])
            try:
                proposal = validate_specification_proposal(revise_specification(deepcopy(request)), request)
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                result.update(status="revision_blocked", revision_error=str(error))
            else:
                result.update(status="pending_new_graph_acceptance", revision_proposal=proposal)
    return result
