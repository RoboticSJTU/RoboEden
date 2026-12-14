"""Select ready work while background feedback and model ranking are pending."""

from roboeden.stages.task_imagination.infra.artifacts import digest as fingerprint
from .versions import blocked_operators, design_snapshot
from roboeden.stages.skill_learning.feedback.ranking import rank_tasks
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic


def live_ranking(board, ranking, assignments):
    """Use previously verified experience and the current immutable graph immediately."""
    design = design_snapshot(board)
    previous_version = ranking.get("graph_version")
    compatible = previous_version in {design["version"], *design["ancestors"]}
    completed = ({int(str(edge).removeprefix("E")) for edge in
                  ranking.get("completed_edges", ranking.get("experience_edges", ()))} if compatible else set())
    active = set(assignments["active_tasks"])
    reserved = set(assignments["reserved_edges"]) - completed
    blocked = blocked_operators(assignments, completed)
    assigned = {job["task"] for job in assignments["assigned"]}
    classes = {row["edge_id"]: row for row in design["classes"]}
    if compatible:
        classes.update({row["edge_id"]: row for row in ranking.get("action_classes", ())
                        if row["edge_id"] in classes})
    candidates = [row for row in design["candidates"] if row["name"] not in assigned | active
                  and set(row["path"]).isdisjoint(blocked)]
    action_classes = list(classes.values())
    rows = rank_tasks(candidates, action_classes, completed_edges=completed, reserved_edges=reserved,
                      experience_edges=completed.intersection(classes))
    key = ranking.get("ranking_input_sha256") if previous_version == design["version"] else None
    if not key:
        key = fingerprint([design["version"], rows, sorted(completed), sorted(reserved)])
    return dict(scene_id=design["graph"]["scene_id"], graph_version=design["version"],
                completed_edges=sorted(completed), ranking_input_sha256=key, ranking_after=rows,
                action_classes=action_classes, moves=ranking.get("moves", []), candidates={row["name"]: row for row in candidates})


def choose_ready_task(board, ranking, available):
    ready = {row["name"] for row in ranking["ranking_after"] if available(ranking["candidates"][row["name"]])}
    if not ready:
        return None, "no_compatible_task"
    key = ranking["ranking_input_sha256"]
    model = board / "model-replans"
    current = model / f"{key}.json"
    for path in dict.fromkeys([current, *sorted(model.glob("*.json"), key=lambda file: file.stat().st_mtime, reverse=True)]):
        if not path.is_file():
            continue
        result = read_json(path)
        if result["graph_version"] == ranking["graph_version"]:
            for choice in result["choices"]:
                if choice["task"] in ready:
                    return {**choice, "ranking_input_sha256": result["ranking_input_sha256"]}, "selected"
    prompt = board / "replan-requests" / f"{key}.json"
    if not prompt.is_file():
        write_atomic(prompt, {field: value for field, value in ranking.items() if field != "candidates"})
    row = next(row for row in ranking["ranking_after"] if row["name"] in ready)
    return dict(task=row["name"], ranking_input_sha256=key, provisional=True,
                reason="Ready in the current heuristic order while model feedback is pending.",
                first_step_check="Verify the exact first source contract from the declared initial state."), "selected_by_heuristic"
