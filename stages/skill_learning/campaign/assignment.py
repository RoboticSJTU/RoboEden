"""Prepare a successor Stage 3 lane from a verified task path and a retired GPU seat."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from support.prompts import render_prompt

from .versions import blocked_operators, design_snapshot
from stages.skill_learning.edge_io import mirror_cases, prepare_edge, read_json, write_atomic


RUNTIME = Path(__file__).resolve().parents[1] / "execution"
# Keep historical isolated command paths in the per-lane delivery.
FEEDBACK_FILES = {
    "support/functions/edge_experience.py": "support/functions/edge_experience.py",
    "support/task_design/stage3_edge_io.py": "stages/skill_learning/edge_io.py",
}


def route_contracts(design, candidate, witness, *, reason, first_step_check=""):
    """Build the same version-pinned contracts for a fresh or redesigned route."""
    graph = design["graph"]
    scene = graph["scene_id"]
    version = design["version"]
    edges = {edge["id"]: edge for edge in graph["edges"]}
    nodes = {node["id"]: node for node in graph["nodes"]}
    classes = {item["edge_id"]: item for item in design["classes"]}
    if [arc["edge_id"] for arc in witness if arc["action"]] != [row["raw_id"] for row in candidate["actions"]]:
        raise ValueError("The task path does not match its pruning witness")

    scopes = []
    for action in candidate["actions"]:
        raw = action["raw_id"]
        edge, label = edges[raw], classes[raw]
        source, target = [nodes[edge[key]] for key in ("source", "target")]
        identifier = f"E{raw}"
        contract = dict(scene_id=scene, operator_id=identifier, source_node=source["label"],
                        target_node=target["label"], instruction=edge["step"]["instruction"],
                        precondition=edge["precondition"], target_state=target["verification_state"])
        scopes.append(dict(scene_id=scene, graph_version=version, edge_id=identifier,
                           source_node=source["label"], target_node=target["label"],
                           skill=label["category"], mechanism="rigid_object_manipulation",
                           operation_scope=label["detail"], constraints=[label["detail"], *action["objects"]],
                           contract=contract, source_state=source["verification_state"],
                           canonical_id=action["id"], effects=edge["effect"], completion=edge["step"].get("completion", edge["effect"])))

    route = []
    for arc in witness:
        source, target = nodes[arc["from"]], nodes[arc["to"]]
        item = dict(source_node=source["label"], target_node=target["label"],
                    source_state=source["verification_state"], target_state=target["verification_state"])
        if arc["action"]:
            operator = f"E{arc['edge_id']}"
            item.update(kind="operator", edge_id=operator, contract=f"contracts/{operator}.json")
        else:
            item.update(kind="state_inclusion", reason="pruned_graph_witness")
        route.append(item)
    terminal = f"S{candidate['terminal']}"
    if not scopes or not route or route[-1]["target_node"] != terminal:
        raise ValueError("The witness must reach the assigned terminal")
    return (
        dict(scene_id=scene, graph_version=version, task=candidate["name"], goal=candidate["title"],
             terminal=terminal, first_step_check=first_step_check, planning_reason=reason, edges=scopes),
        dict(route=route, source=route[0]["source_node"], predicate_definitions=graph["unification"]["canonical_predicates"],
             object_symbols=graph["object_symbols"]),
    )


def prepare_assignment(board, repository, pruning, run, ranking, job, predecessor, *, seat=None):
    assignments_file = board / "assignments.json"
    assignments = read_json(assignments_file)
    task = job["task"]
    if any(row["task"] == task for row in assignments["assigned"]):
        raise ValueError("Task already has a run")
    if run.exists() or not run.parent.is_relative_to(repository / "runs/task_development"):
        raise ValueError("Choose an unused Stage 3 run within this checkout")
    if predecessor is None:
        if seat is None:
            raise ValueError("A new assignment needs a registered GPU seat")
        tokens = read_json(board / "gpu-tokens.json")
        ready = read_json(board / "gpu/ready.json")
        credential = dict(lane=seat, token=tokens[seat], host=ready["host"], port=ready["port"])
    else:
        retired = next(row for row in assignments["assigned"] if row["task"] == predecessor)
        if predecessor in assignments["active_tasks"]:
            raise ValueError("The previous task still owns the development seat")
        old = (board / retired["run"]).resolve()
        if not old.is_relative_to(repository / "runs/task_development"):
            raise ValueError("The predecessor is outside this checkout")
        credential = read_json(old / "gpu_lease.json")
        seat = credential["lane"]
    if len(assignments["active_tasks"]) >= read_json(board / "campaign.json")["max_active_tasks"]:
        raise ValueError("All development seats are assigned")

    design = design_snapshot(board)
    candidate = next(row for row in design["candidates"] if row["name"] == task)
    done = set(ranking.get("completed_edges", []))
    unavailable = (set(assignments["reserved_edges"]) - done) | blocked_operators(assignments, done)
    if not set(candidate["path"]).isdisjoint(unavailable):
        raise ValueError("The assigned route overlaps an active or blocked undeveloped edge")
    if design["version"] != ranking["graph_version"]:
        raise ValueError("Refresh the ranking after the campaign graph changes")
    witness = candidate.get("witness")
    if witness is None:
        witness = next(row["witness"] for row in read_json(pruning)["task_terminals"] if row["task"] == task)
    plan, route = route_contracts({**design, "classes": ranking["action_classes"]}, candidate, witness,
                                  reason=job["reason"], first_step_check=job["first_step_check"])
    scopes = plan["edges"]
    terminal = plan["terminal"]
    first = scopes[0]["edge_id"]
    entry = dict(task=task, run=str(run), start=first, path=candidate["path"],
                 after_ranking=job["ranking_input_sha256"], previous_slot=predecessor, seat=seat)

    with TemporaryDirectory(prefix=".dispatch-", dir=run.parent) as directory:
        prepared = Path(directory) / run.name
        prepared.mkdir()
        write_atomic(prepared / "edge-plan.json", plan)
        write_atomic(prepared / "route-witness.json", route)
        for scope in scopes:
            write_atomic(prepared / "contracts" / f"{scope['edge_id']}.json", scope["contract"])
        dispatch = prepared / "dispatch"
        dispatch.mkdir()
        for name in ("gpu_lease.py", "stage_phase.py"):
            shutil.copyfile(RUNTIME / name, dispatch / name)
        (dispatch / "feedback.md").write_text(render_prompt("stage3/feedback.md.j2") + "\n")
        write_atomic(prepared / "gpu_lease.json", credential)
        (prepared / "gpu_lease.json").chmod(0o600)
        shutil.copyfile(repository / "support/docs/edge-development-experience.md", prepared / "feedback-spec.md")
        write_atomic(dispatch / "action-classes.json", ranking["action_classes"])
        (prepared / ".codex").mkdir()
        (prepared / ".codex/config.toml").write_text("# Connect to the official host only after its brokered startup.\n")
        for name, source in FEEDBACK_FILES.items():
            destination = prepared / "feedback_runtime" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repository / source, destination)
        (prepared / "startup.md").write_text(render_prompt("stage3/assignment.md.j2", lane=run.name,
            node=terminal, task=task, first_edge=first, seat=seat) + "\n")
        mirror_cases(board / "experience_registry", prepared / "experience_registry")
        packet = prepare_edge(prepared, first)
        write_atomic(prepared / "first-edge-context.json", {"path": str(packet.relative_to(prepared))})
        entry["seed_case_count"] = read_json(packet)["case_count"]
        prepared.rename(run)

    assignments["assigned"].append(entry)
    assignments["active_tasks"].append(task)
    assignments["reserved_edges"] = sorted({edge for row in assignments["assigned"]
        if row["task"] in assignments["active_tasks"] for edge in row.get("development_path", row["path"])})
    write_atomic(assignments_file, assignments)
    return entry
