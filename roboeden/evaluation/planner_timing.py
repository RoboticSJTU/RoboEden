"""Correct evaluation decision timings from observed model transport retries only."""

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path


RECORD = "planner_retry_adjustments.json"


def retry_windows(task):
    """Pair a failed stream send with the next actual send, not a planned backoff."""
    try:
        session = json.loads((task / "session.json").read_text())
        return turn_retry_windows(task, session["thread_id"], session["turn_id"])
    except (OSError, ValueError, KeyError):
        return []


def turn_retry_windows(task, thread_id, turn_id):
    try:
        db = (task / "codex-home/logs_2.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(db, uri=True, timeout=0.1)) as conn:
            rows = conn.execute(
                """SELECT ts, ts_nanos, target FROM logs
                   WHERE thread_id=? AND instr(feedback_log_body, ?) > 0 AND (
                     (target='feedback_tags' AND instr(feedback_log_body,'responses_websocket.stream_request{') > 0
                      AND instr(feedback_log_body,'endpoint="/responses"') > 0) OR
                     (target='codex_core::responses_retry' AND instr(feedback_log_body,'retrying sampling request') > 0))
                   ORDER BY ts,ts_nanos,id""",
                (thread_id, turn_id),
            ).fetchall()
    except (OSError, ValueError, KeyError, sqlite3.Error):
        return []
    last_send = interrupted = None
    windows = []
    for sec, nanos, target in rows:
        stamp = sec * 10**9 + nanos
        if target == "feedback_tags":
            if (
                last_send is not None
                and interrupted is not None
                and last_send <= interrupted < stamp
            ):
                windows.append((last_send, interrupted, stamp))
            last_send, interrupted = stamp, None
        else:
            interrupted = stamp
    return windows


def adjustment(windows, start_ms, end_ms, wall):
    if not all(
        isinstance(v, (float, int)) and math.isfinite(v)
        for v in (start_ms, end_ms, wall)
    ):
        return None
    # Never transfer deductions across tool execution or adjacent decisions.
    matched = [w for w in windows if start_ms * 10**6 <= w[0] < w[2] <= end_ms * 10**6]
    excluded = sum(w[2] - w[0] for w in matched) / 1e9
    if not 0 < excluded <= wall:
        return None
    return dict(
        wall_seconds=wall,
        excluded_retry_seconds=excluded,
        decision_seconds=wall - excluded,
        windows=[
            dict(failed_request_ns=a, retry_notice_ns=b, next_request_ns=c)
            for a, b, c in matched
        ],
    )


def export_adjustments(root):
    """Persist corrected evaluation data alongside (not over) immutable transport evidence."""
    task = Path(root) / "task"
    windows = retry_windows(task)
    if not windows or not (task / "events.jsonl").is_file():
        return {}
    previous_ms = previous_t = None
    entries = {}
    with (task / "events.jsonl").open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            event = json.loads(line)
            method, t = event["method"], event["elapsed_seconds"]
            item = event["params"].get("item", {})
            kind = item.get("type")
            if kind in ("userMessage", "mcpToolCall") and method == "item/completed":
                previous_ms, previous_t = item.get("completedAtMs"), t
            elif previous_t is not None and (
                (kind == "mcpToolCall" and method == "item/started")
                or method == "turn/completed"
            ):
                raw = t - previous_t
                end_ms = (
                    item.get("startedAtMs")
                    if method == "item/started"
                    else (previous_ms + raw * 1000 if previous_ms is not None else None)
                )
                corrected = adjustment(windows, previous_ms, end_ms, raw)
                if corrected:
                    entries[item["id"] if method == "item/started" else "turn_end"] = (
                        corrected
                    )
                previous_t = previous_ms = None
    if entries:
        from roboeden_runtime._io import atomic_json
        atomic_json(
            task / RECORD,
            {
                "version": 1,
                "method": "exclude_failed_stream_send_to_retry_send",
                "entries": entries,
            },
        )
    return entries
