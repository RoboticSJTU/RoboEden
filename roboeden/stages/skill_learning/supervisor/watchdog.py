"""Independent wall-clock review. Never count a heartbeat, process or token spend as acceptance."""

import time

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from .events import lane
from .mailbox import acknowledge


def optional(path):
    try:
        return read_json(path)
    except (ValueError, OSError):
        return {}


def audit(root, *, now=None, interval=600):
    now = time.time() if now is None else now
    state = read_json(root / "state.json")
    previous = optional(root / "audit.json")
    beat = optional(root / "worker.json")
    checks = []
    signals = []
    alive = beat.get("ticks") and process_identity(beat["pid"]) == beat["ticks"]
    elapsed = now - beat.get("epoch", 0)
    worker = (
        "running"
        if alive and elapsed <= beat.get("timeout", interval)
        else "overdue"
        if alive
        else "not_running"
    )
    if worker == "running" and beat.get("phase") == "error":
        worker = "error_retrying"
    checks.append(
        dict(
            agent="supervisor",
            status=worker,
            phase=beat.get("phase"),
            action="Inspect worker and recover it without relaunching leads"
            if worker != "running"
            else "Continue",
        )
    )
    for path in sorted((root / "requests").glob("*/*/conversation.jsonl")):
        # Completed historical calls are not agents with outstanding work.
        folder = path.parent
        if (folder / "response.json").exists():
            continue
        last = path.read_text().splitlines()[-1:]
        import json

        try:
            event = json.loads(last[0])["event"]
        except (IndexError, ValueError, KeyError):
            event = "unknown"
        status = (
            "failed"
            if event == "request_failed"
            else "overdue"
            if now - path.stat().st_mtime > interval
            else "in_flight"
        )
        checks.append(
            dict(
                agent=f"{folder.parent.name}/{folder.name}",
                status=status,
                action="Inspect model request"
                if status != "in_flight"
                else "Wait for bounded request",
            )
        )
    for jid, j in state["jobs"].items():
        if j["status"] in {"accepted", "paused"}:
            continue
        run = lane(root, state, j)
        receipts = []
        for p in run.glob("host/control/logs/*/result.json"):
            r = optional(p)
            if r.get("action_id") == p.parent.name and r.get("status"):
                receipts.append(
                    (p.stat().st_mtime, str(p.relative_to(run)), r["status"])
                )
        latest = max(receipts, default=(0, None, None))
        elapsed = max(0, now - max(j.get("start_epoch", now), latest[0]))
        trace = optional(run / "agent_trace/summary.json")
        prior = {c["agent"]: c for c in previous.get("checks", [])}
        lead_turn_closed = False
        for tid, a in trace.get("agents", {}).items():
            turns = list(a.get("turns", {}).values())
            if not turns:
                continue
            turn = max(turns, key=lambda t: t["start_epoch"])
            done = turn.get("end_epoch") is not None
            child_status = "turn_ended" if done else "turn_open"
            if a.get("role") == "task_development" and not a.get("parent_thread_id"):
                lead_turn_closed |= done
            checks.append(
                dict(
                    agent=tid,
                    job=jid,
                    role=a.get("role"),
                    status=child_status,
                    action="Confirm delegated work returned to the lead"
                    if done
                    else "Check role evidence",
                )
            )
        status = "observing"
        real_dead = (
            not state["simulation"]
            and j.get("pid")
            and process_identity(j["pid"]) != j.get("start_ticks")
        )
        if j.get("provider_wait"):
            status = "waiting_provider_quota"
        elif real_dead or j["status"] == "launch_pending":
            status = "unconfirmed_worker"
        elif lead_turn_closed:
            status = "lead_turn_ended_before_acceptance"
        elif elapsed >= interval:
            status = "no_recent_execution_evidence"
        checks.append(
            dict(
                agent=jid,
                job=jid,
                status=status,
                last_receipt=latest[1],
                receipt_status=latest[2],
                new_runtime_evidence=latest[1]
                != prior.get(jid, {}).get("last_receipt"),
                seconds_since_runtime_evidence=round(elapsed),
                verified_task_progress=False,
                action="Wait for the scheduled same-seat quota retry" if status == "waiting_provider_quota"
                else "Investigate original evidence; continue or report exact dependency"
                if status != "observing"
                else "Continue",
            )
        )
        if status not in {"observing", "waiting_provider_quota"}:
            signals.append(jid)
            # Never start a second lead or issue a physical retry on the basis of a timeout.
            acknowledge(
                run,
                "development-review.json",
                dict(
                    kind="investigate",
                    epoch=now,
                    latest_receipt=latest[1],
                    action=checks[-1]["action"],
                ),
            )
    report = dict(
        epoch=now, interval_seconds=interval, checks=checks, investigations=signals
    )
    write_atomic(root / "audits" / (str(int(now * 1000)) + ".json"), report)
    write_atomic(root / "audit.json", report)
    # Audit stays visible even while the model worker is stuck.
    write_atomic(root / "public" / "audit.json", report)
    return report


def investigate(root, state, models, transport=None):
    """The guardian detects liveness failures; the supervisor issues evidence-based follow-ups."""
    from .planning import ask
    from .store import save
    from roboeden.stages.task_imagination.infra.artifacts import digest

    report = optional(root / "audit.json")
    targets = {
        key
        for key in report.get("investigations", [])
        if key in state["jobs"] and not state["jobs"][key].get("provider_wait")
        and state["jobs"][key]["status"] not in {"accepted", "paused"}
    }
    if not targets or state.get("last_review") == report["epoch"]:
        return
    sc = state["scene"]
    brief = {
        k: {
            "task": state["jobs"][k]["packet"]["task"],
            "working_on": state["jobs"][k].get("working_on"),
            "watchdog": [c for c in report["checks"] if c.get("job") == k],
        }
        for k in sorted(targets)
    }
    reply = ask(
        root,
        "supervisor",
        models,
        brief,
        root / sc["board"] / "observations" / sc["id"] / "agentview.png",
        template="review",
        **({"transport": transport} if transport else {}),
    )
    checks = reply["checks"]
    if (
        not isinstance(checks, dict)
        or set(checks) != targets
        or not all(isinstance(v, str) and v.strip() for v in checks.values())
    ):
        raise ValueError("Expected a diagnostic check for each unfinished job")
    for jid, message in checks.items():
        acknowledge(
            lane(root, state, state["jobs"][jid]),
            "supervisor-review.json",
            dict(kind="investigate", report_epoch=report["epoch"], diagnostic=message),
        )
    state["last_review"] = report["epoch"]
    save(root, state, "watchdog_followup", checks=checks, report_sha256=digest(report))
