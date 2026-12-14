"""Corroborate a late terminal record against the original independent planner turn."""

import json

from roboeden.stages.skill_learning.edge_io import inside, read_json


def planner_closed(run, replay):
    base = run.resolve()
    folder = inside(base, replay)
    if folder.parent != base / "planner-runs":
        return False
    try:
        final = read_json(inside(folder, "result.json"))
        session = read_json(inside(folder, "session.json"))
        tid, turn = session["thread_id"], session["turn_id"]
        if (not tid or not turn or final.get("thread_id") != tid or final.get("turn_id") != turn
                or final.get("outcome_source") != "planner"
                or final.get("execution_mode") != "whole_task_benchmark"
                or final.get("status") not in {"completed", "stopped"}):
            return False
        with inside(folder, "events.jsonl").open() as stream:
            for line in stream:
                if '"turn/completed"' not in line:
                    continue
                event = json.loads(line)
                params = event.get("params", {})
                ended = params.get("turn", {})
                if (event.get("method") != "turn/completed" or params.get("threadId") != tid
                        or ended.get("id") != turn or ended.get("status") != "completed"):
                    continue
                messages = [item for item in ended.get("items", []) if item.get("type") == "agentMessage"]
                if messages:
                    answer = json.loads(messages[-1]["text"])
                    return all(answer[k] == final[k] for k in ("status", "reason"))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False
