"""Allow one fresh decision after a known pre-submit timeout, never replay an action."""
import json
from pathlib import Path

RECEIPT = "Planning timed out before trajectory submission; no action was executed."
MESSAGE = ("The last skill exhausted only its individual planning deadline before trajectory submission; "
           "it did not end the task budget. Continue the same live task from the returned views. "
           "Consider a different safe approach, observation, or another unfinished subgoal. "
           "Do not replay the failed command, infer a successful effect, or bypass collision checks. "
           "If there is no safe productive alternative you may stop. The original host clock is unchanged.")


def recoverable(conclusion, actions, *, used, stop_file):
    if used or not stop_file or Path(stop_file).exists() or conclusion.get("status") != "stopped" or not actions:
        return False
    # Only reconsider an explicit timeout-related conclusion. Never reinterpret a safety stop.
    reason = conclusion.get("reason", "").lower()
    if ("timed out" not in reason and "timeout" not in reason) or any(
            tag in reason for tag in ("unsafe", "no safe", "external stop", "interrupted", "unknown outcome", "budget exhausted")):
        return False
    last = actions[-1]
    result = last.get("result") or {}
    if last.get("status") != "completed" or result.get("isError") or last.get("error"):
        return False
    for block in result.get("content", []):
        if block.get("type") != "text":
            continue
        try:
            receipt = json.loads(block["text"])
        except (ValueError, TypeError, KeyError):
            continue
        if isinstance(receipt, dict) and (receipt.get("status"), receipt.get("reason")) == ("not_executed", RECEIPT):
            return True
    return False
