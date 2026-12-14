"""Lead-confirmed development outcomes are telemetry, not verified scheduling experience."""

from datetime import datetime

from roboeden.stages.skill_learning.edge_io import read_json
from .action_names import locate
from .contract import evidence


def complete(job, run, event, stamp):
    ref = event["action"]
    step = locate(job["packet"]["sequence"], ref) + 1
    if job.get("working_on") != ref:
        raise ValueError("Complete only the current action")
    trail = job["activity"]
    start = next((e for e in reversed(trail) if e["kind"] == "action_started"), {})
    if start.get("reference") != ref or start.get("assignment") != event["assignment"]:
        raise ValueError("No matching action start on this assignment")
    proof = evidence(run, event["evidence"])
    path = evidence(run, event["receipt"])
    rec = read_json(path)
    if (
        path.parent.parent != run.resolve() / "host/control/logs"
        or path.name != "result.json"
        or rec.get("action_id") != path.parent.name
        or rec.get("status") != "completed"
        or rec.get("command_outcome_unknown") is not False
        or not rec.get("final_observation_id")
        or not rec.get("executions")
        or path.stat().st_mtime < start["time"]
        or (
            rec.get("started_at")
            and datetime.fromisoformat(rec["started_at"]).timestamp() < start["time"]
        )
        or proof.stat().st_mtime < start["time"]
        or proof == path
    ):
        raise ValueError(
            "Supply a successful current controller receipt and separate outcome evidence"
        )
    if any(
        e["receipt"]["file"] == event["receipt"]["file"]
        for e in trail
        if e["kind"] == "action_completed"
    ):
        raise ValueError("That physical receipt already confirmed an action")
    op = job["operators"][step - 1]
    # A Lead may confirm from the original receipt after an interruption. Persist
    # the final attempt and its observed effect in one supervisor transaction.
    last = trail[-1]
    if not (
        last["kind"] == "action_attempt"
        and last["reference"] == ref
        and (
            last.get("attempt_evidence") == event["receipt"]
            or last.get("trial", {}).get("action_id") == rec["action_id"]
        )
    ):
        trail.append(
            dict(
                start,
                kind="action_attempt",
                time=stamp,
                trial=rec,
                attempt_evidence=event["receipt"],
            )
        )
    trail.append(
        dict(
            kind="action_completed",
            time=stamp,
            step=step,
            operator=op,
            reference=ref,
            assignment=event["assignment"],
            action_skill=rec.get("action"),
            receipt=event["receipt"],
            evidence=event["evidence"],
        )
    )
    job["working_on"] = None
    return dict(step=step, operator=op, action=ref)


def first_completions(jobs):
    """One timestamp per distinct scene-scoped operator, independent of retries or graph IDs."""
    first = {}
    for job in jobs:
        for e in job.get("activity", []):
            if e["kind"] == "action_completed":
                op, stamp = e["operator"], e["time"]
                first[op] = min(first.get(op, stamp), stamp)
    return first


def planning_followup(receipt):
    """A known zero-motion planning bottleneck needs investigation, not a longer lease."""
    from math import isfinite

    if not isinstance(receipt, dict) or not (
        receipt.get("status") == "not_executed"
        and receipt.get("command_outcome_unknown") is False
        and type(receipt.get("action_steps")) is int and receipt["action_steps"] == 0
        and receipt.get("executions") == []
        and receipt.get("input_observation_id")
        and receipt["input_observation_id"] == receipt.get("final_observation_id")
    ):
        return None
    timing = receipt.get("timings")
    wall = timing.get("total_wall_seconds") if isinstance(timing, dict) else None
    if type(wall) not in {float, int} or not isfinite(wall) or wall <= 30:
        return None
    return {
        "kind": "slow_zero_motion_attempt",
        "seconds": wall,
        "action_id": receipt.get("action_id"),
        "next": "Use original inputs to identify the dominant planning or perception cost. "
                "Test a changed hypothesis offline before another live attempt. "
                "Do not extend the lease, repeat the same search, or infer a physical success.",
    }
