"""Resolve the lead's current language action against the published graph, not a historical edge number."""

from .action_names import locate


def working_edges(graph, jobs):
    names = {t["name"]: t["id"] for t in graph["tasks"]}
    highlights = []
    for jid, j in jobs.items():
        ref = j.get("working_on")
        if j["scene"] != graph["scene_id"] or j["status"] != "active" or ref is None:
            continue
        edges = sorted(
            (
                e
                for e in graph["merged_graph"]["edges"]
                if e["task_id"] == names[j["task"]]
                and e["path_id"] == j["path"]
                and e.get("outcome_id") == "expected"
            ),
            key=lambda e: e["step"]["index"],
        )
        seq = [e["step"]["instruction"] for e in edges]
        if seq != j["packet"]["sequence"]:
            # Do not guess on a stale/ambiguous match. Other tasks can still be displayed.
            continue
        replay = ref == {"phase": "l5"}
        for edge in edges if replay else [edges[locate(seq, ref)]]:
            highlights.append(
                dict(
                    job=jid,
                    task=j["task"],
                    action=edge["step"]["instruction"],
                    reference=ref,
                    scope="l5" if replay else "action",
                    task_id=edge["task_id"],
                    raw=edge["id"],
                    group=edge["merge_group_id"],
                )
            )
    return highlights
