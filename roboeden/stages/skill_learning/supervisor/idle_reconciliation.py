"""Trusted per-lane proof for an interrupted finite command."""

import json
import time
from roboeden.stages.skill_learning.edge_io import read_json
from roboeden.stages.skill_learning.execution.offline_idle import snapshot


def interrupted_replay(root, state, jid, run, ticket):
    """Reconcile one interrupted lease. Releasing capacity never confers a robot success."""
    from roboeden.stages.skill_learning.practice.l5_contract import matches_call, receipt_order, successor
    from roboeden.stages.skill_learning.edge_io import digest, inside
    from roboeden.stages.skill_learning.execution.offline_idle import phase_gone

    job = state["jobs"][jid]
    live = not phase_gone(ticket["lease"], int(job["start_ticks"]))
    lifecycle = root / "gpu/replays" / (ticket["lease"] + ".json")
    if ticket["lane"] != job["task"] or (live and not lifecycle.is_file()):
        raise ValueError("Lane is not proven idle")
    event_file = job.get("rework", {}).get("review_id", "")
    source = inside(run / "supervisor-outbox", event_file)
    if lifecycle.exists():
        registered = read_json(lifecycle)
        if registered["status"] != "interrupted" or registered["ticket"] != ticket:
            raise ValueError("Lease has no terminal interrupted host record")
        folder = inside(run, registered["replay"])
        ev = None
    elif source.is_file() and job["events"].get(event_file) == digest(source):
        ev = read_json(source)
        if ev.get("kind") != "l5_submit":
            raise ValueError("Expected the interrupted replay submission")
        folder = inside(run, ev["replay"])
    else:
        # Non-planner action development: release capacity only, never infer task or edge completion.
        phase_path = root / "gpu/phases" / (ticket["lease"] + ".json")
        if not phase_path.is_file():
            raise ValueError(
                "No trusted pre-phase controller inventory; keep lane quarantined"
            )
        phase = read_json(phase_path)
        if phase["status"] != "interrupted" or phase["ticket"] != ticket:
            raise ValueError("Phase not terminated")
        snapshot(run)
        logs = run / "host/control/logs"
        keys = sorted(
            p.name
            for p in logs.iterdir()
            if p.is_dir() and p.name not in set(phase["before"])
        )
        if not keys:
            raise ValueError(
                "No new terminal receipt proves the physical boundary; inspect the original phase"
            )
        from datetime import datetime

        observations = sorted(
            (read_json(logs / k / "result.json") for k in keys),
            key=lambda v: v["started_at"],
        )
        obs = observations[0]["input_observation_id"]
        for rec in observations:
            if (
                datetime.fromisoformat(rec["started_at"]).timestamp()
                < phase["started_at"]
            ):
                raise ValueError("Receipt predates this lease")
            obs, _ = successor(rec, rec["action_id"], obs)
        return dict(
            ticket=ticket,
            job=jid,
            receipts=keys,
            final_observation=obs,
            verdict=None,
            checked_at=time.time(),
        )
    initial = read_json(folder / "input.json")
    if (
        folder.parent != run / "planner-runs"
        or initial["instruction"] != job["packet"]["task"]
        or initial.get("step_index") != 0
        or (folder / "input.json").stat().st_mtime < job["l5_epoch"]
    ):
        raise ValueError("Replay is not this assignment's last frozen L5")
    journal = [
        json.loads(line)
        for line in (root / "gpu/events.jsonl").read_text().splitlines()
    ]
    starts = [
        e["time"]
        for e in journal
        if e.get("lease") == ticket["lease"]
        and e.get("lane") == job["task"]
        and e["event"] == "started"
    ]
    if (
        len(starts) != 1
        or starts[0] < job["l5_epoch"]
        or (folder / "input.json").stat().st_mtime < starts[0]
    ):
        raise ValueError("Replay is not from the blocked lease")
    calls = read_json(folder / "actions.json")
    starts_ids = []
    ends_ids = []
    with (folder / "events.jsonl").open() as f:
        for line in f:
            event = json.loads(line)
            item = event.get("params", {}).get("item", {})
            if item.get("type") == "mcpToolCall":
                if event["method"] == "item/started":
                    starts_ids.append(item["id"])
                elif event["method"] == "item/completed":
                    ends_ids.append(item["id"])
    if (
        not starts_ids
        or starts_ids != ends_ids
        or ends_ids != [c["id"] for c in calls]
        or len(set(ends_ids)) != len(calls)
    ):
        raise ValueError("Incomplete planner call lifecycle")
    obs = initial["observation_id"]
    from datetime import datetime

    logs = run / "host/control/logs"
    recent = {
        p.parent.name
        for p in logs.glob("*/result.json")
        if datetime.fromisoformat(read_json(p)["started_at"]).timestamp() >= starts[0]
    }
    if ev is None:
        ordered = sorted(
            recent,
            key=lambda k: datetime.fromisoformat(
                read_json(logs / k / "result.json")["started_at"]
            ),
        )
        ev = {"receipts": ordered}
    keys = receipt_order(ev, len(calls))
    if set(keys) != recent:
        raise ValueError("Unaccounted controller activity in the interrupted lease")
    for key, call in zip(keys, calls, strict=True):
        rec = read_json(logs / key / "result.json")
        matches_call(call, rec, starts[0])
        obs, _ = successor(rec, key, obs)
    snapshot(run)
    if live:
        from .replay_inference import park
        park(root, run, ticket, int(job["start_ticks"]), obs)
    if not phase_gone(ticket["lease"], int(job["start_ticks"])):
        raise ValueError("Lane activity changed during verification")
    return dict(
        ticket=ticket,
        job=jid,
        final_observation=obs,
        receipts=keys,
        submission=event_file,
        verdict=None,
        checked_at=time.time(),
    )
