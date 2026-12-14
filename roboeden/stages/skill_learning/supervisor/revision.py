"""Apply one bounded, evidence-backed route change to the supervised task."""

from roboeden.services.mcps.local_sequence import server as local

from roboeden.stages.skill_learning.edge_io import read_json
from .action_names import splice
from .contract import evidence, packet_ok, text_action
from roboeden.stages.task_imagination.task_graph.routes import routes
from .planning import ask
from roboeden.stages.task_imagination.scheduling.seat_ranking import step_keys
from .store import scene_data, version


def revise(root, state, jid, event, run, models, transport):
    job = state["jobs"][jid]
    sid = job["scene"]
    sc = state["scene"]
    note = event["observation"]
    if not isinstance(note, str) or not note.strip():
        raise ValueError("Describe the observed reason for the change")
    evidence(run, event["evidence"])
    start, count, new_sequence = splice(job["packet"]["sequence"], event)
    replacement = event["after"]
    if (
        type(start) != int
        or type(count) != int
        or not (0 <= start <= start + count <= len(job["operators"]))
    ):
        raise ValueError("Invalid splice in assigned sequence")
    if not isinstance(replacement, list) or not all(
        text_action(a) for a in replacement
    ):
        raise ValueError("Expected replacement actions")
    current = scene_data(root, state, sid)
    scope = read_json(root / "inputs" / sid / "scope.json")
    scope.update(
        draft=current["draft"],
        change={
            "task": job["task"],
            "path_index": int(job["path"].split("-")[1]) - 1,
            "start": start,
            "count": count,
            "replacement": replacement,
        },
    )
    task = next(t for t in scope["draft"]["tasks"] if t["task_name"] == job["task"])
    brief = {
        "task": job["packet"]["task"],
        "selected_path": task["paths"][scope["change"]["path_index"]],
        "initial_state": scope["draft"]["initial_state"],
        "required_initial_facts": task["required_initial_facts"],
        "predicates": scope["draft"]["predicates"],
        "object_ids": scope["inventory"]["reference_ids"],
        "change": scope["change"],
        "observation": note,
    }
    image = root / sc["board"] / "observations" / sid / "agentview.png"
    patch = ask(
        root, "local_sequence", models, brief, image, scope=scope, transport=transport
    )
    draft, graph = local.apply(scope, patch)
    new = version(root, sid, draft, graph)
    if new == sc["version"]:
        raise ValueError("Patch made no change")
    old = sc["version"]
    pinned = {**sc["pinned"], job["task"]: job["path"]}
    route = routes(graph, pinned)[job["task"]]
    if route["sequence"] != new_sequence:
        raise ValueError("Rebuilt graph does not match lead edit")
    packet_ok({"task": route["task"], "sequence": route["sequence"]})
    sc["pinned"] = pinned
    job.update(
        version=new,
        operators=route["operators"],
        capability_steps=step_keys(route),
        packet={"task": route["task"], "sequence": route["sequence"]},
    )
    packet_ok(job["packet"])
    sc["version"] = new
    return {
        "parent": old,
        "version": new,
        "change": scope["change"],
        "operation": event["operation"],
        "before": event["before"],
        "after": event["after"],
        "working_on": event["working_on"],
        "patch": patch,
    }
