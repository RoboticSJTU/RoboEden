"""Attribute logged usage to versioned action names, not to volatile graph IDs."""

import json
from bisect import bisect_left
from .development import first_completions
from roboeden.stages.task_imagination.reporting.usage import task_usage, planner_tokens, reported_development_tokens
from .events import lane
from roboeden.stages.skill_learning.practice.usage import include_planner_sessions


def usage(root, state, job, *, completion_times=None):
    run = lane(root, state, job)
    attempts = []
    starts = []
    metadata = {}
    opened = {}
    final_skills = {}
    if completion_times is None:
        completion_times = sorted(first_completions(state["jobs"].values()).values())
    for e in job.get("activity", []):
        key = json.dumps([e["assignment"], e["reference"]], sort_keys=True)
        if e["kind"] == "action_completed":
            final_skills[key] = e.get("action_skill")
            starts.append((e["time"], json.dumps([e["assignment"], None]), None))
        elif e["kind"] in ("l5_started", "l5_finished", "scope_ended"):
            starts.append((e["time"], key, None))
        elif e["kind"] == "action_started":
            starts.append((e["time"], key, None))
            metadata.setdefault(key, (e.get("category"), bisect_left(completion_times, e["time"])))
            opened.setdefault(e["operator"], e["time"])
        else:
            trial = e["trial"]
            attempts.append(
                dict(
                    edge=key,
                    recorded=e["time"],
                    tokens=planner_tokens(trial),
                    development_tokens=reported_development_tokens(trial),
                    context=None,
                )
            )
    include_planner_sessions(run, starts, attempts)
    jid = next((k for k, j in state["jobs"].items() if j["lane"] == job["lane"]), None)
    result = task_usage(
        run,
        root / "launches",
        list(metadata),
        attempts,
        {},
        recovery_logs=(root / "recovery" / jid).glob("*/resume.jsonl") if jid else (),
        scopes=sorted(starts),
        persistent_scopes=True,
        milestones=dict(
            started=[(stamp, 1) for stamp in opened.values()],
            completed=[(stamp, 1) for stamp in first_completions([job]).values()],
        ),
    )
    for row in result["edges"]:
        row["action_skill"] = final_skills.get(row["edge"])
        row["category"], row["completed_edges_at_start"] = metadata.get(row["edge"], (None, None))
    # After L5 stops, unattributed work belongs to the task, not to the replay.
    unscoped = [row for row in result["edges"] if json.loads(row["edge"])[1] is None]
    if result["unallocated"] is not None:
        result["unallocated"] += sum(row["total"] or 0 for row in unscoped)
    result["edges"] = [row for row in result["edges"] if row not in unscoped]
    return result
