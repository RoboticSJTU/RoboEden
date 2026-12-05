"""Read per-role failed request spans without persisting any model data."""
import json
from pathlib import Path


def records(directory):
    try:
        with (Path(directory) / "request_retries.jsonl").open() as f:
            for line in f:
                if line.endswith("\n"):
                    yield json.loads(line)
    except FileNotFoundError:
        pass


def windows(directory, end, *, monotonic=False):
    index = int(monotonic)
    pending = None
    result = []
    for row in records(directory):
        if row["kind"] == "failed" and pending is None:
            pending = row["start"][index]
        elif row["kind"] == "resend" and pending is not None:
            result.append((pending, row["start"][index]))
            pending = None
    if pending is not None:
        result.append((pending, end))
    return result


def unresolved(directory):
    pending = False
    for row in records(directory):
        if row["kind"] == "failed": pending = True
        if row["kind"] == "answered": pending = False
    return pending


def awaiting_classification(directory, now=None, *, overrun=0):
    """A send near the budget boundary can still prove to be unavailable service."""
    import time
    try:
        _, began = json.loads((Path(directory) / "request_waiting.json").read_text())
    except (FileNotFoundError, ValueError):
        return False
    return max(0, overrun) <= (time.monotonic() if now is None else now) - began <= 61
