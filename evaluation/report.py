"""Summarize host receipts without promoting planner judgements to an oracle verdict."""

import html
import json
from pathlib import Path

from roboeden_runtime._io import atomic_json


def read_lines(path):
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def write_report(root):
    root = Path(root)

    def read(relative, default):
        p = root / relative
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default

    task = read(
        "task/result.json",
        {
            "status": "stopped",
            "reason": "No planner conclusion received",
            "outcome_source": "host",
        },
    )
    host = read("host/host.json", {})
    gate = read("host/control/action_gate.json", {})
    actions = read("task/actions.json", [])
    skill_events = read_lines(root / "host/control/logs/actions.jsonl")
    repair_events = read_lines(root / "repair/events.jsonl")
    diagnostics, by_id = [], {}
    for event in skill_events:
        if not event.get("result_file"):
            continue
        detail = read("host/control/logs/" + event["result_file"], {})
        if detail:
            result = {
                k: detail.get(k)
                for k in (
                    "action",
                    "request",
                    "status",
                    "reason",
                    "phase",
                    "action_steps",
                    "command_outcome_unknown",
                    "planner_feedback",
                    "automatic_return",
                    "final_images",
                )
            }
            diagnostics.append(result)
            by_id[event["action_id"]] = result

    online = bool(host.get("task_control", {}).get("online_skill_repair"))
    receipts = {
        e["index"]: e for e in repair_events if e.get("event") == "execution_receipt"
    }
    unknown = {
        e["index"]
        for e in repair_events
        if e.get("event") == "execution_outcome_unknown"
    }
    admissions = gate.get("selected_skills", [])
    ledger = []
    for fallback, admitted in enumerate(admissions):
        index = admitted.get("index", fallback + 1)
        receipt = receipts.get(index, {})
        if online:
            detail = by_id.get(receipt.get("action_id"), {})
        else:
            detail = diagnostics[fallback] if fallback < len(diagnostics) else {}
        ledger.append(
            {
                **admitted,
                "actor": "skill-repair" if receipt.get("request_id") else "planner",
                "request_id": receipt.get("request_id"),
                "action_id": receipt.get("action_id"),
                "status": "unknown"
                if index in unknown
                else detail.get("status") or receipt.get("status"),
                "reason": detail.get("reason"),
                "arguments": detail.get("request"),
            }
        )

    available = (root / "host/evidence/recording.mp4").is_file()
    result = {
        "skill_diagnostics": diagnostics,
        "video_available": available,
        "task": task,
        "host_status": host.get("status"),
        "selected_skills": admissions,
        "planner_actions": actions,
        "skill_events": skill_events,
        "action_ledger": ledger,
        "online_skill_repair": online,
        "repair_events": repair_events,
        "repair_handoffs": [e for e in repair_events if e["event"] == "handoff"],
        "video": "host/evidence/recording.mp4",
        "video_frames": host.get("video_frames", 0),
        "external_stop": (root / "STOP").exists(),
        "independent_task_success": None,
        "scope": "Original-world evaluation; task completion is the planner judgement, not independent ground-truth acceptance",
    }
    from .planner_timing import export_adjustments
    corrections = export_adjustments(root)
    if corrections:
        result["planner_retry_adjustments"] = corrections
    from .system_timing import Clock, KEY
    result[KEY] = Clock(root).measure()
    atomic_json(root / "report.json", result)

    def esc(value):
        return html.escape(str(value))

    status_label = {
        "completed": "Completed",
        "stopped": "Stopped",
        "failed": "Failed",
        "partial": "Partially executed",
        "not_executed": "Not executed",
        "unknown": "Outcome unknown",
        "validated": "Validated",
        "blocked": "Not validated",
    }
    rows = "".join(
        f"<tr><td>{entry['index']}</td><td>{'Repair agent' if entry['actor'] == 'skill-repair' else 'Planner'}</td>"
        f"<td>{esc(entry['tool'])}</td><td>{esc(status_label.get(entry['status'], 'No receipt'))}</td>"
        f"<td>{esc(entry['reason'] or '')}</td></tr>"
        for entry in ledger
    )
    panels = []
    blocked = sum(e.get("event") == "request_blocked" for e in repair_events)
    if online:
        for failure in (
            e for e in repair_events if e.get("event") == "preflight_failed"
        ):
            phase = {"agent_start": "Agent startup", "catalog_review": "Catalog review"}.get(
                failure.get("phase"), "Unknown phase"
            )
            panels.append(
                f"<p>Online repair preflight failed ({phase}). <code>{esc(failure.get('reason', 'unknown'))}</code></p>"
            )
        if blocked:
            panels.append(
                f"<p>Repair requests blocked during preflight · {blocked}. These requests never reached handoff or execution.</p>"
            )
    for exchange in result["repair_handoffs"]:
        published = exchange.get("published")
        revision = (
            f"<p>Active revision <code>{esc(published['name'])}@{esc(published['revision'][:12])}</code></p>"
            if published
            else "<p>No new revision was activated.</p>"
        )
        receipt = (
            f'<a href="{esc(exchange["receipt"])}">Original action receipt</a>'
            if exchange.get("receipt") and (root / exchange["receipt"]).is_file()
            else "No final action receipt"
        )
        request_id = exchange["request_id"]
        request = read(f"repair/{request_id}/request.json", {})
        panels.append(
            f"<article><h3>{esc(status_label[exchange['status']])} · {esc(request.get('skill') or 'Missing capability')}</h3>"
            f"<p><b>Goal</b> {esc(request.get('goal', ''))}</p><p><b>Supporting evidence</b> {esc(request.get('evidence', ''))}</p>"
            f"<p><b>Agent feedback</b> {esc(exchange['summary'])}</p>{revision}<p>{receipt}</p></article>"
        )
    if online and not result["repair_handoffs"]:
        requests = [e for e in repair_events if e["event"] == "request"]
        if requests:
            panels.append("<p>The gateway logged a repair request but received no complete handoff.</p>")
        elif not blocked:
            panels.append("<p>The gateway logged no repair requests.</p>")
    if not online:
        panels.append("<p>Online repair was disabled for this run.</p>")
    video = (
        '<video controls preload="metadata" src="host/evidence/recording.mp4"></video>'
        if available
        else "<p>No execution video was recorded.</p>"
    )
    pictures = (
        "".join(
            f'<figure><img src="host/evidence/{esc(Path(path).name)}"><figcaption>Final state · {esc(name)}</figcaption></figure>'
            for name, path in host.get("final_images", {}).items()
            if (root / "host/evidence" / Path(path).name).is_file()
        )
        or "<p>No final images were recorded.</p>"
    )
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Stage 4 · Original scene evaluation</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font:16px system-ui;background:#f3f5f8;color:#1c2939;max-width:1100px;margin:40px auto;padding:24px}}section{{background:white;padding:24px;border-radius:12px;margin:20px 0}}video,img{{max-width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}td,code{{overflow-wrap:anywhere}}figure{{margin:18px 0}}</style>
<h1>Stage 4 · Original scene evaluation</h1>
<section><h2>Run outcome · {esc(status_label.get(task["status"], task["status"]))}</h2><p>{esc(task.get("reason", ""))}</p>
<p>Host status · {esc(status_label.get(host.get("status"), host.get("status", "Unknown")))}. Verify task completion independently of the planner's assessment.</p>
<p><b>Task</b> {esc(read("task/input.json", {}).get("instruction", "No task received"))}</p></section>
<section><h2>Online repair handoffs</h2>{"".join(panels)}</section>
<section><h2>Execution video</h2>{video}<p>{result["video_frames"]} frames. The recording excludes model inference and waiting time.</p></section>
<section><h2>Action log</h2><p>Admitted calls · {len(admissions)} (including unexecuted calls and repair trials). <a href="report.json">Full JSON report</a></p>
<table><thead><tr><th>Order</th><th>Actor</th><th>Skill</th><th>Outcome</th><th>Diagnostics</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>Final images</h2>{pictures}</section></html>"""
    (root / "report.html").write_text(page, encoding="utf-8")
