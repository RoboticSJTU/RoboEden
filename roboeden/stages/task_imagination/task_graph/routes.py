"""Project verified graph routes onto stable, scene-scoped merged operator identities."""

from roboeden.stages.task_imagination.task_graph.original import original_routes
from roboeden.stages.task_imagination.proposal.sequence_contract import compile_draft
from roboeden.stages.task_imagination.proposal.validation import adapt_joint_response, validate_joint_records
from roboeden.stages.task_imagination.task_graph.coverage import action_key, covered_sequences
from roboeden.stages.task_imagination.task_graph.build import build_region_graph, build_scene_graph
from roboeden.stages.task_imagination.task_graph.verify_paths import verify_records
from roboeden.stages.task_imagination.infra.artifacts import digest


def rebuild(draft, scope):
    result = compile_draft(draft, scope["inventory"])
    scene = scope["scene"]
    records = adapt_joint_response(
        scene["scene_id"], scene["tasks"], scene["entities"], result
    )
    validation = validate_joint_records(records, result, scene["entities"])
    if not validation["valid"]:
        raise ValueError(f"Invalid local sequence: {validation['issues'][:3]}")
    verified = {r["task"]: r for r in verify_records(records)}
    if not all(
        verified[r["task"]["name"]]["valid"]
        for r in records
        if r["decomposition"].get("feasible")
    ):
        raise ValueError("Revised scene has an invalid path")
    graph = build_scene_graph(records, verified)
    graph["region_graph"] = graph["merged_graph"] = build_region_graph(graph)
    graph.update(
        initial_state=result["initial_state"],
        equivalent_task_groups=result["equivalent_task_groups"],
        unification={"canonical_predicates": result["predicates"]},
    )
    return graph


def routes(graph, pinned=None):
    """Do not equate raw per-task IDs or carry numeric graph IDs across revisions."""
    merged = graph["merged_graph"]
    nodes = {n["id"]: n["verification_state"] for n in merged["nodes"]}
    keys = {
        e: digest(
            [
                graph["scene_id"],
                nodes[g["source"]],
                nodes[g["target"]],
                g["precondition"],
                g["effect"],
                g["outcome_category"],
            ]
        )
        for g in merged["edge_groups"]
        for e in g["edge_ids"]
    }
    fields = {e["id"]: e for e in graph["edges"]}
    tasks = {t["name"]: t for t in graph["tasks"]}
    result = {}
    for row in original_routes(graph)["task_terminals"]:
        name = row["task"]
        edges = [fields[a["edge_id"]] for a in row["witness"]]
        if pinned and name in pinned:
            edges = sorted(
                (
                    e
                    for e in fields.values()
                    if e["task_id"] == tasks[name]["id"]
                    and e["path_id"] == pinned[name]
                    and e.get("outcome_id") == "expected"
                ),
                key=lambda e: e["step"]["index"],
            )
            if not edges:
                raise ValueError("Pinned path disappeared")
        result[name] = {
            "task": tasks[name]["instruction"],
            "path": edges[0]["path_id"],
            "sequence": [e["step"]["instruction"] for e in edges],
            "coverage_steps": [action_key(e) for e in edges],
            "operators": [keys[e["id"]] for e in edges],
            "objects": [e["step"]["object_ids"] for e in edges],
        }
    return result


def development_routes(graph, pinned=None, protected=()):
    selected = routes(graph, pinned)
    covered = covered_sequences({k: r["coverage_steps"] for k, r in selected.items()}, protected)
    return {k: row for k, row in selected.items() if k not in covered}, covered
