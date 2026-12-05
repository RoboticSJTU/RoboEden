"""Evidence chronology and independent instruction-level review; reference matches are telemetry."""

from datetime import datetime
import re

VERDICTS = {"pass", "fail"}


def receipt_order(event, count):
    if "receipts" in event and "groups" in event:
        raise ValueError("Use receipts or historical groups, not both")
    ids = event.get("receipts")
    if ids is None:
        groups = event.get("groups")
        if not isinstance(groups, list) or not all(
            isinstance(g, list) and g for g in groups
        ):
            raise ValueError("Expected chronological controller receipt IDs")
        ids = [key for group in groups for key in group]
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) != count
        or not all(
            isinstance(k, str) and re.fullmatch("[A-Za-z0-9_-]+", k) for k in ids
        )
        or len(set(ids)) != count
    ):
        raise ValueError(
            "Cover each original planner call exactly once in execution order"
        )
    return ids


def successor(rec, key, observation):
    if (
        rec.get("input_observation_id") != observation
        or rec.get("action_id") != key
        or rec.get("command_outcome_unknown") is not False
    ):
        raise ValueError("Unverified controller identity, predecessor or outcome")
    end = rec["final_observation_id"]
    a, i = observation.rsplit(":", 1)
    b, k = end.rsplit(":", 1)
    steps = rec.get("action_steps")
    if a != b or type(steps) is not int or int(k) - int(i) != steps:
        raise ValueError("Discontinuous controller observations")
    # Older active-view receipts reported ambiguous geometry as a failure before
    # any controller submission. Preserve the observation, never award an action.
    view_refusal = (
        rec.get("status") == "failed"
        and rec.get("action") == "view_localized_target"
        and rec.get("phase") == "target_perception"
        and rec.get("reason") == "target_geometry_ambiguous"
        and rec.get("primary_execution") is None
        and rec.get("automatic_return") is None
    )
    if (
        steps == 0
        and (rec.get("status") == "not_executed" or view_refusal)
        and rec.get("execution") is None
        and rec.get("executions") == []
        and end == observation
    ):
        return end, False
    if steps <= 0 or rec.get("status") != "completed" or not rec.get("executions"):
        raise ValueError("Unverified controller action")
    return end, True


def decision(value, sequence, moved):
    if (
        not isinstance(value, dict)
        or value.get("goal") not in VERDICTS
        or value.get("order") not in VERDICTS | {"not_required"}
    ):
        raise ValueError("Missing instruction or explicit-order verdict")
    matches = value.get("matches")
    if not isinstance(matches, list):
        raise ValueError("Expected a list of optional reference matches")
    refs, calls = set(), set()
    for match in matches:
        ref, endpoint = match["reference"], match["after_call"]
        if (
            type(ref) is not int
            or type(endpoint) is not int
            or not 1 <= ref <= len(sequence)
            or not 1 <= endpoint <= len(moved)
            or not moved[endpoint - 1]
            or ref in refs
            or endpoint in calls
        ):
            raise ValueError("Invalid or duplicated reference attribution")
        refs.add(ref)
        calls.add(endpoint)
    if value["goal"] == "pass" and value["order"] in {"not_required", "pass"}:
        return None
    issue = value.get("rework")
    if (
        not isinstance(issue, dict)
        or issue.get("stage") not in {"action", "planner", "evidence"}
        or not all(
            isinstance(issue.get(k), str) and issue[k].strip()
            for k in ("reason", "next")
        )
        or (
            issue.get("at_call") is not None
            and (
                type(issue["at_call"]) is not int
                or not 1 <= issue["at_call"] <= len(moved)
            )
        )
    ):
        raise ValueError(
            "An unsuccessful instruction review needs a specific repair finding"
        )
    return issue


def matches_call(call, rec, earliest):
    if (
        call.get("server") != "roboeden-skills"
        or call.get("tool") != rec.get("action")
        or call.get("status") != "completed"
        or datetime.fromisoformat(rec["started_at"]).timestamp() < earliest
    ):
        raise ValueError(
            "Controller receipt does not match the independent planner call"
        )
