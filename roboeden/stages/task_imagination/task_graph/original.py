"""Select verified paths before graph minimization or practice."""
from collections import defaultdict

from ..proposal.handoff import satisfied_paths


def original_routes(graph):
    indexed = defaultdict(list)
    for edge in graph["edges"]:
        if edge.get("outcome_id", "expected") == "expected":
            indexed[edge["task_id"], edge["path_id"]].append(edge)
    routes = []
    for task in graph["tasks"]:
        verification = task["verification"]
        if task.get("feasible") is False or not verification.get("valid") or satisfied_paths(task):
            continue
        verified = {item["path_id"] for item in verification["paths"]
                    if item.get("valid") and item.get("connected") is not False
                    and item.get("provenance_valid") is not False}
        paths = sorted((path for path in task["paths"] if path.get("complete", "required_initial_facts" in task and task.get("feasible")) and path["path_id"] in verified),
                       key=lambda path: (len(path["atomic_steps"]), path["path_id"]))
        for path in paths:
            edges = sorted(indexed[task["id"], path["path_id"]], key=lambda edge: edge["step"]["index"])
            if (not edges or [edge["step"] for edge in edges] != path["atomic_steps"]
                    or any(left["target"] != right["source"] for left, right in zip(edges, edges[1:]))):
                continue
            terminal = edges[-1]["target"]
            routes.append(dict(task=task["name"], terminal=terminal, representative_terminal=terminal,
                               original_action_count=len(edges), witness=[
                                   {"action": True, "edge_id": edge["id"], "from": edge["source"], "to": edge["target"]}
                                   for edge in edges]))
            break
    return dict(scene_id=graph["scene_id"], status="verified_original_paths", task_terminals=routes,
                retained_edges=[])
