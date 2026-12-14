"""Back off a dead relay's terminal quota failure without pausing or reassigning its task."""

import json
from .store import save


def quota_failure(log):
    """Inspect only the last CLI turn's structured failure, never agent prose or tool output."""
    if not log.is_file():
        return None
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 16384))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except (UnicodeError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        kind = entry.get("type")
        if kind in {"turn.completed", "turn.started", "thread.started"}:
            break
        if kind == "turn.failed":
            error = entry.get("error")
            if isinstance(error, dict):
                msg = error.get("message", "")
                if isinstance(msg, str) and (
                    "usage limit" in msg.lower()
                    or "selected model is at capacity" in msg.lower()
                    or error.get("code")
                    in {"insufficient_quota", "usage_limit_reached"}
                ):
                    return msg[:600]
            break
    return None


def quota_retry(root, state, jid, run, now):
    """None: ordinary incident. False: still waiting. True: same-seat probe is due."""
    job = state["jobs"][jid]
    ticks = job["start_ticks"]
    wait = job.get("provider_wait", {})
    if wait.get("ticks") != ticks:
        log = (
            root / job["relay_log"]
            if job.get("relay_log")
            else root / "launches" / (run.name + ".jsonl")
        )
        message = quota_failure(log)
        if not message:
            return None
        delay = min(3600, max(300, 2 * job.get("quota_delay", 0)))
        job["quota_delay"] = delay
        wait = job["provider_wait"] = dict(
            ticks=ticks, since=now, retry_at=now + delay, reason=message
        )
        save(root, state, "waiting_provider_quota", job=jid, **wait)
    return now >= wait["retry_at"]
