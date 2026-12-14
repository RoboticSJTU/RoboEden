"""Independent, read-only liveness inspection. Only the supervisor owns recovery decisions."""

import time

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic


def last_activity(run, job):
    stamps = [job["start_epoch"], job.get("resumed_epoch", 0)]
    # Trace observer heartbeat and watchdog inbox writes are not developer progress.
    for pat in (
        "work.md",
        ".codex/sessions/*/*/*/rollout-*.jsonl",
        "planner-runs/*/events.jsonl",
        "host/control/logs/*/result.json",
        "supervisor-outbox/*.json",
    ):
        for f in run.glob(pat):
            try:
                stamps.append(f.stat().st_mtime)
            except FileNotFoundError:
                continue  # A transient work file can disappear during inspection.
    return max(stamps)


def inspect(root, state, now=None):
    from .events import lane

    if state["simulation"] or not (root / "recovery-policy.json").is_file():
        return
    now = time.time() if now is None else now
    policy = read_json(root / "recovery-policy.json")
    threshold = max(300, policy["stall_seconds"])
    gpu = (
        read_json(root / "gpu/status.json")
        if (root / "gpu/status.json").exists()
        else {}
    )
    blocked = set(gpu.get("blocked", []))
    alerts = {}
    for jid, j in state["jobs"].items():
        if jid not in policy.get("enabled_jobs", state["jobs"]):
            continue
        if j["status"] == "launch_pending" or (
            j["status"] == "active" and not j.get("start_ticks")
        ):
            stamp = j["start_epoch"]
            alerts[jid] = dict(
                reason="unconfirmed_launch",
                last_activity=stamp,
                eligible_at=stamp + threshold,
                relay_ticks=None,
                phase="startup",
            )
            continue
        if j["status"] != "active":
            continue
        run = lane(root, state, j)
        dead = process_identity(j["pid"]) != j["start_ticks"]
        reason = "relay_exited" if dead else "no_recent_work"
        stamp = last_activity(run, j)
        if j["task"] in blocked:
            ticket = next(t for t in gpu["active"] if t["lane"] == j["task"])
            lifecycle = root / "gpu/replays" / (ticket["lease"] + ".json")
            if not lifecycle.is_file():
                lifecycle = root / "gpu/phases" / (ticket["lease"] + ".json")
            if lifecycle.is_file():
                record = read_json(lifecycle)
                stamp = record.get("finished_at", stamp)
            reason = "lane_blocked"
        if dead or reason == "lane_blocked" or now - stamp >= threshold:
            alerts[jid] = {
                "reason": reason,
                "last_activity": stamp,
                "eligible_at": stamp + threshold,
                "relay_ticks": j["start_ticks"],
                "phase": j.get("working_on"),
            }
    path = root / "recovery-alerts.json"
    if not path.exists() or read_json(path).get("alerts") != alerts:
        write_atomic(path, {"observed_at": now, "alerts": alerts})
