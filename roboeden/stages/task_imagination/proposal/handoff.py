"""Derive downstream task lists without rewriting the reviewed Sequence evidence."""

from roboeden.stages.task_imagination.infra.artifacts import write_json


def satisfied_paths(task):
    """A verified complete empty path is an explicit witness, not a missing path."""
    verification = task.get("verification", {})
    if task.get("feasible") is not True or verification.get("valid") is not True:
        return []
    verified = {row["path_id"] for row in verification.get("paths", [])
                if row.get("valid") is True and row.get("connected") is not False
                and row.get("provenance_valid") is not False}
    return [p["path_id"] for p in task.get("paths", [])
            if p["path_id"] in verified and p.get("atomic_steps") == []
            and p.get("complete", "required_initial_facts" in task) is True]


def exclusions(graph):
    return {t["name"]: paths for t in graph["tasks"] if (paths := satisfied_paths(t))}


def handoff_scene(scene, excluded):
    return {**scene, "tasks": [t for t in scene["tasks"] if t["name"] not in excluded]}


def write_handoff(output, graphs, scenes, records):
    """Publish only reviewed, non-initial-goal tasks; keep the graph as source evidence."""
    skipped = {g["scene_id"]: exclusions(g) for g in graphs}
    available = {(g["scene_id"], t["name"]) for g in graphs for t in g["tasks"]
                 if t["name"] not in skipped[g["scene_id"]]}
    catalog = [{**s, "tasks": [t for t in s["tasks"] if (s["scene_id"], t["name"]) in available]}
               for s in scenes if s["scene_id"] in skipped]
    write_json(output / "tasks.json", catalog)
    write_json(output / "decompositions.json", [r for r in records if (r["scene_id"], r["task"]["name"]) in available])
    write_json(output / "initially_satisfied.json", skipped)
