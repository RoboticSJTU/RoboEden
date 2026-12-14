"""Durable per-task stop latches; a pause never becomes a runnable candidate."""

import json
from collections import Counter
from hashlib import sha256

import tomllib

from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.skill_learning.execution.gpu_lease import active_tickets
from .mailbox import acknowledge
from .store import ROOT

CONFIG = ROOT / "roboeden/services/config/stage3-development.toml"


def settings(root):
    path = root / CONFIG.name
    values = tomllib.loads((path if path.exists() else CONFIG).read_text())["limits"]
    # Accept old run-local snapshots without reenabling a wall-time budget.
    values.pop("action_seconds", None)
    if values.keys() != {"action_tokens", "task_tokens"} or any(
        type(v) != int or v <= 0 for v in values.values()
    ):
        raise ValueError("Stage 3 token limits must be positive integers")
    return values


def over_budget(measured, limits):
    total = measured["total"]
    if total is not None and total > limits["task_tokens"]:
        return dict(
            reason="Task token limit exceeded",
            tokens=total,
            limit=limits["task_tokens"],
        )
    costs = Counter()
    for row in measured["edges"]:
        _, ref = json.loads(row["edge"])
        if isinstance(ref, str) or isinstance(ref, dict) and "name" in ref:
            costs[json.dumps(ref, sort_keys=True)] += row["total"] or 0
    for key, used in costs.items():
        if used > limits["action_tokens"]:
            return dict(
                reason="Action token limit exceeded",
                action=json.loads(key),
                tokens=used,
                limit=limits["action_tokens"],
            )
    return None


def latch(root, job, run, reason):
    # Trusted copy survives restarts and gates the physical broker independently.
    path = root / "gpu" / "paused" / sha256(job["task"].encode()).hexdigest()
    if not path.exists():
        write_atomic(path, reason)
    reason = read_json(path)
    if not (run / "supervisor-inbox/task-paused.json").is_file():
        acknowledge(run, "task-paused.json", dict(status="paused", **reason))
    status = root / "gpu/status.json"
    active = active_tickets(read_json(status)) if status.exists() else []
    if not any(t["lane"] == job["task"] for t in active) and not (
        run / "supervisor-inbox/pause-stop.json"
    ).is_file():
        acknowledge(run, "pause-stop.json", dict(status="paused", **reason))
    return reason


def check(root, state, job, run, limits):
    from .telemetry import usage

    path = root / "gpu" / "paused" / sha256(job["task"].encode()).hexdigest()
    reason = (
        read_json(path)
        if path.exists()
        else over_budget(usage(root, state, job), limits)
    )
    return latch(root, job, run, reason) if reason else None


def hold(root, job, run, reason):
    details = latch(root, job, run, reason)
    job.update(status="paused", pause=details, working_on=None)
    return details
