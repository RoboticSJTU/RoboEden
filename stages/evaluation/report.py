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
        "completed": "完成",
        "stopped": "停止",
        "failed": "失败",
        "partial": "部分执行",
        "not_executed": "未执行",
        "unknown": "结果未知",
        "validated": "已验证",
        "blocked": "未验证",
    }
    rows = "".join(
        f"<tr><td>{entry['index']}</td><td>{'修复代理' if entry['actor'] == 'skill-repair' else '规划器'}</td>"
        f"<td>{esc(entry['tool'])}</td><td>{esc(status_label.get(entry['status'], '无回执'))}</td>"
        f"<td>{esc(entry['reason'] or '')}</td></tr>"
        for entry in ledger
    )
    panels = []
    blocked = sum(e.get("event") == "request_blocked" for e in repair_events)
    if online:
        for failure in (
            e for e in repair_events if e.get("event") == "preflight_failed"
        ):
            phase = {"agent_start": "代理启动", "catalog_review": "目录检查"}.get(
                failure.get("phase"), "阶段未知"
            )
            panels.append(
                f"<p>在线修复预检失败（{phase}）：<code>{esc(failure.get('reason', 'unknown'))}</code>。</p>"
            )
        if blocked:
            panels.append(
                f"<p>规划器调用了修复工具，但有 {blocked} 次请求在预检处被拦截，未交接或执行修复动作。</p>"
            )
    for exchange in result["repair_handoffs"]:
        published = exchange.get("published")
        revision = (
            f"<p>本轮启用修订：<code>{esc(published['name'])}@{esc(published['revision'][:12])}</code></p>"
            if published
            else "<p>未启用新修订。</p>"
        )
        receipt = (
            f'<a href="{esc(exchange["receipt"])}">原始动作回执</a>'
            if exchange.get("receipt") and (root / exchange["receipt"]).is_file()
            else "无最后动作回执"
        )
        request_id = exchange["request_id"]
        request = read(f"repair/{request_id}/request.json", {})
        panels.append(
            f"<article><h3>{esc(status_label[exchange['status']])} · {esc(request.get('skill') or '能力缺口')}</h3>"
            f"<p><b>目标：</b>{esc(request.get('goal', ''))}</p><p><b>请求依据：</b>{esc(request.get('evidence', ''))}</p>"
            f"<p><b>代理反馈：</b>{esc(exchange['summary'])}</p>{revision}<p>{receipt}</p></article>"
        )
    if online and not result["repair_handoffs"]:
        requests = [e for e in repair_events if e["event"] == "request"]
        if requests:
            panels.append("<p>网关已登记修复请求，但没有收到完整交接。</p>")
        elif not blocked:
            panels.append("<p>网关没有登记修复请求。</p>")
    if not online:
        panels.append("<p>本轮未启用在线修复。</p>")
    video = (
        '<video controls preload="metadata" src="host/evidence/recording.mp4"></video>'
        if available
        else "<p>未生成物理执行录像。</p>"
    )
    pictures = (
        "".join(
            f'<figure><img src="host/evidence/{esc(Path(path).name)}"><figcaption>结束状态：{esc(name)}</figcaption></figure>'
            for name, path in host.get("final_images", {}).items()
            if (root / "host/evidence" / Path(path).name).is_file()
        )
        or "<p>没有记录结束画面。</p>"
    )
    page = f"""<!doctype html>
<!-- roboeden:human-review-report -->
<html lang="zh-CN"><meta charset="utf-8"><title>Stage 4 · 原始场景评估</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font:16px system-ui;background:#f3f5f8;color:#1c2939;max-width:1100px;margin:40px auto;padding:24px}}section{{background:white;padding:24px;border-radius:12px;margin:20px 0}}video,img{{max-width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}td,code{{overflow-wrap:anywhere}}figure{{margin:18px 0}}</style>
<h1>Stage 4 · 原始场景评估</h1>
<section><h2>运行结论：{esc(status_label.get(task["status"], task["status"]))}</h2><p>{esc(task.get("reason", ""))}</p>
<p>主机：{esc(status_label.get(host.get("status"), host.get("status", "未知")))}。规划器的完成判断不等于独立验收。</p>
<p><b>任务：</b>{esc(read("task/input.json", {}).get("instruction", "未收到任务"))}</p></section>
<section><h2>在线修复交接</h2>{"".join(panels)}</section>
<section><h2>物理执行录像</h2>{video}<p>共 {result["video_frames"]} 帧；不包含模型推理和等待时间。</p></section>
<section><h2>动作明细</h2><p>共准入 {len(admissions)} 次，包含未执行和修复试验。<a href="report.json">完整机器记录</a></p>
<table><thead><tr><th>顺序</th><th>控制方</th><th>技能</th><th>结果</th><th>诊断</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>结束画面</h2>{pictures}</section></html>"""
    (root / "report.html").write_text(page, encoding="utf-8")
