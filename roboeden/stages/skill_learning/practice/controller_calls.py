"""Distinguish pre-controller API rejection from a missing motion receipt."""

from datetime import datetime

from .l5_contract import matches_call, receipt_order
from .reconciled_replay import planner_closed
from roboeden.stages.skill_learning.edge_io import read_json


def drawer_format_rejection(call):
    args = call.get("arguments") or {}
    return (call.get("server") == "roboeden-skills" and call.get("tool") == "place_in_open_drawer"
            and call.get("status") == "failed" and call.get("error") is None
            and any(args.get(k) is not None for k in ("floor_hints", "front_hints", "interior_hints"))
            and any(args.get(k) is not None for k in ("destination_hints", "preferred_center_hint", "destination"))
            and (call.get("result") or {}).get("content") == [{
                "type": "text", "text": "Error executing tool place_in_open_drawer: Choose one drawer hint format per call"
            }])


def bind(root, run, job, event, calls):
    omitted = [dict(planner_call=i, id=c["id"], tool=c["tool"]) for i, c in enumerate(calls, 1)
               if drawer_format_rejection(c)]
    if not omitted:
        return calls, receipt_order(event, len(calls)), []
    physical = [c for c in calls if not drawer_format_rejection(c)]
    ids = receipt_order(event, len(physical))
    # The error string alone is not proof. Require the original closed planner turn
    # and a matching ended host lease, with every new controller transaction accounted for.
    if not planner_closed(run, event["replay"]):
        raise ValueError("Unverified planner termination")
    leases = [rec for path in (root / "gpu/replays").glob("*.json") if
              (rec := read_json(path))["ticket"]["lane"] == job["task"]
              and rec["replay"] == event["replay"] and rec["started_at"] >= job["l5_epoch"]]
    if len(leases) != 1 or leases[0]["status"] != "ended" or not leases[0]["terminal_file_present"]:
        raise ValueError("Expected one completed host lease")
    lease = leases[0]
    phase = read_json(root / "gpu/phases" / (lease["ticket"]["lease"] + ".json"))
    if phase["status"] != "ended" or phase["ticket"] != lease["ticket"]:
        raise ValueError("Controller inventory belongs to a different phase")
    logs = run / "host/control/logs"
    observed = {p.name for p in logs.iterdir() if p.is_dir()} - set(phase["before"])
    if observed != set(ids):
        raise ValueError("Unaccounted controller activity; do not ignore a failed call")
    previous = lease["started_at"]
    for call in calls:
        start, end = call["startedAtMs"] / 1000, call["completedAtMs"] / 1000
        if not previous <= start <= end <= lease["finished_at"]:
            raise ValueError("Planner calls overlap or fall outside the lease")
        previous = end
    for call, key in zip(physical, ids, strict=True):
        rec = read_json(logs / key / "result.json")
        matches_call(call, rec, lease["started_at"])
        start, end = (datetime.fromisoformat(rec[k]).timestamp() for k in ("started_at", "finished_at"))
        if not call["startedAtMs"]/1000 - .001 <= start <= end <= call["completedAtMs"]/1000 + .001:
            raise ValueError("Controller action outside its bound tool call")
    return physical, ids, omitted
