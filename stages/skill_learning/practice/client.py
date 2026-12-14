"""Run-local lead telemetry: python supervisor_client.py KIND < payload.json (from the run root).

action_started: {"action":"Grasp knob."}; action_attempt: {"action":"Grasp knob.","evidence":"relative/file.json"}
l5_started / l5_finished: {} (independent test of the task instruction).
chain_change: operation, before, after, working_on, observation, evidence; insertions also need anchor.
Progress is not acceptance. Read supervisor-inbox for acknowledgments and investigations.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4


def start_context(run):
    """Discover the run-local product's lazy tool registrations inside the lead sandbox."""
    source = run / "agent_generated/library_mcp/src"
    if not (source / "action_skills/server.py").is_file():
        return {}
    script = (
        "import asyncio,json,sys; sys.path.insert(0,sys.argv[1]); "
        "from action_skills.server import create_server; "
        "print(json.dumps(sorted({t.name for t in asyncio.run(create_server(None).list_tools())})))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(source.resolve())],
            capture_output=True,
            text=True,
            timeout=12,
            check=True,
        )
        return {"action_skills": json.loads(result.stdout)}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def post(run, kind, data):
    packet = json.loads((run / "assignment.json").read_text())
    # Read the most recently acknowledged packet; a rejected edit does not change it.
    for p in sorted((run / "supervisor-inbox").glob("*.json")):
        ack = json.loads(p.read_text())
        if ack.get("status") == "revised":
            packet["sequence"] = ack["sequence"]
    if kind not in (
        "action_started",
        "action_attempt",
        "action_completed",
        "chain_change",
        "l5_started",
        "l5_finished",
        "task_paused",
        "recovery_requested", "recovery_ready", "recovery_checkpoint",
        "sync_product",
        "l5_submit",
        "reconstruction_begin", "reconstruction_impact", "reconstruction_publish",
        "reconstruction_cancel", "reconstruction_sync",
    ):
        raise ValueError("Unknown lead event")
    fields = ("receipt", "checkpoint", "evidence") if kind == "recovery_checkpoint" else ("receipt", "evidence") if kind == "action_completed" else ("evidence",) if kind in ("action_attempt", "chain_change", "task_paused", "recovery_requested") else ()
    for field in fields:
        path = (run / data[field]).resolve(strict=True)
        if not path.is_relative_to(run.resolve()):
            raise ValueError("Evidence outside the assigned run")
        data = {
            **data,
            field: {
                "file": str(path.relative_to(run.resolve())),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
        }
    msg = {
        **data,
        "kind": kind,
        "assignment": hashlib.sha256(
            json.dumps(packet, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
    }
    out = run / "supervisor-outbox"
    out.mkdir(exist_ok=True)
    tmp = out / (uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(msg))
    name = str(time.time_ns()) + "-" + uuid4().hex + ".json"
    os.replace(tmp, out / name)
    return name


def wait_ack(run, name, timeout=720):
    limit = time.monotonic() + timeout
    while time.monotonic() < limit:
        path = run / "supervisor-inbox" / name
        if path.exists():
            ack = json.loads(path.read_text())
            if ack.get("error"):
                raise ValueError(ack["error"])
            return ack
        if (run / "supervisor-inbox/task-paused.json").exists():
            raise ValueError("Task is paused; stop development")
        time.sleep(0.25)
    raise TimeoutError(
        f"No acknowledgment yet: {name}. Inspect the existing event; do not replay motion."
    )


def send(run, kind, data, *, wait=False):
    if (run / "supervisor-inbox/task-paused.json").is_file():
        raise ValueError("Task is paused; no new development")
    if (
        kind in ("action_started", "l5_started")
        or kind == "chain_change"
        and data.get("working_on") is not None
    ):
        ticket = post(run, "sync_product", {})
        if wait:
            wait_ack(run, ticket)
            inventory = start_context(run)
            if not inventory:
                raise ValueError(
                    "Cannot enumerate the synchronized product registry; inspect it before development"
                )
            data = {**data, **inventory}
        data = {**data, "checkpoint": ticket}
    name = post(run, kind, data)
    if not wait:
        return name
    ack = wait_ack(run, name)
    if "action_skills" in data:
        ack["available_action_skills"] = data["action_skills"]
    return ack


if __name__ == "__main__":
    run, kind, payload = Path.cwd(), sys.argv[1], json.load(sys.stdin)
    payload.pop("action_skills", None)
    print(json.dumps(send(run, kind, payload, wait=True), ensure_ascii=False))
