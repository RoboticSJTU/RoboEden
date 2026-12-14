"""Recover the original supervised assignment; never infer safety from silence alone."""

import json
import os
from pathlib import Path
import shutil
import time
from uuid import UUID

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.task_imagination.infra.model_config import codex_flags
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.skill_learning.execution.offline_idle import snapshot
from . import handoff
from . import relay as relay_process
from .events import lane
from .mailbox import acknowledge
from .idle_reconciliation import interrupted_replay
from .store import ROOT, save
from .provider_wait import quota_retry
from .retry_decision import approved
from .checkpoint_coverage import coverage, gap_retry_key

STALL_SECONDS = 300


def root_threads(run, launch_log=None):
    summary = run / "agent_trace/summary.json"
    trace = read_json(summary) if summary.is_file() else {"observers": {}}
    pairs = {}
    for a in trace["observers"].values():
        src = a["source"]
        if a.get("role") == "task_development" and src["kind"] == "desktop":
            pairs[str(UUID(src["root_thread_id"]))] = True
    if launch_log and launch_log.is_file():
        with launch_log.open() as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("type") == "thread.started":
                    pairs[str(UUID(record["thread_id"]))] = True
                    break
    isolated = []
    for f in (run / ".codex/sessions").glob("*/*/*/rollout-*.jsonl"):
        with f.open() as stream:
            meta = json.loads(stream.readline())["payload"]
        if (
            meta.get("source") == "exec"
            and not meta.get("parent_thread_id")
            and meta.get("cwd") == str(run)
        ):
            isolated.append(str(UUID(meta["id"])))
    pristine = not (
        (run / "session.json").exists()
        or any(run.glob("host*/control"))
        or any((run / "supervisor-outbox").glob("*.json"))
    )
    if len(pairs) <= 1 and not isolated and pristine:
        return (
            next(iter(pairs), None),
            None,
        )  # Initial exec may have died before creating a thread.
    if len(pairs) != 1 or len(set(isolated)) != 1:
        raise ValueError("Cannot establish the unique original relay and isolated Lead")
    return next(iter(pairs)), isolated[0]


def session_processes(run, earliest_tick):
    """Match descendants even when a relay exited. Includes the isolated host and detached workers."""
    markers = {
        f"{key}={value}".encode()
        for key, value in (
            ("ROBOEDEN_TRACE_RUN", run),
            ("CODEX_HOME", run / ".codex"),
            ("HOME", run / ".home"),
            ("ROBOEDEN_RUN_CONFIG", run / "agent_config.toml"),
        )
    }
    found = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
            if (
                p.stat().st_uid != os.getuid()
                or int(stat[19]) < earliest_tick
                or stat[0] in {"X", "Z"}
            ):
                continue
            if markers.intersection((p / "environ").read_bytes().split(b"\0")):
                found.append(int(p.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def quiet(run, job):
    if session_processes(run, int(job["start_ticks"])):
        return False
    if (run / "session.json").exists():
        snapshot(
            run
        )  # Both controller locks available; every issued action has a known terminal outcome.
    return True


def relay_alive(j):
    return bool(j.get("start_ticks") and process_identity(j["pid"]) == j["start_ticks"])


def progress_key(run, job):
    from roboeden.stages.task_imagination.infra.artifacts import digest

    return digest(
        [
            sorted(
                p.parent.name for p in (run / "host/control/logs").glob("*/result.json")
            ),
            job.get("l5_event"),
            job.get("working_on"),
            job.get("rework", {}).get("review_id"),
            job.get("recovered_checkpoints", {}),
            len(job.get("activity", [])),
        ]
    )


def action_evidence(run, job):
    """List leads for human/Lead inspection, not inferred completions."""
    ref = job.get("working_on")
    if not ref or ref == {"phase": "l5"}:
        return None
    start = next(
        (
            e
            for e in reversed(job.get("activity", []))
            if e["kind"] == "action_started" and e["reference"] == ref
        ),
        None,
    )
    if not start:
        return None

    def recent(pattern):
        return sorted(
            str(p.relative_to(run))
            for p in run.glob(pattern)
            if p.is_file() and p.stat().st_mtime >= start["time"]
        )

    return dict(
        action=ref,
        controller_receipts=recent("host/control/logs/*/result.json"),
        trial_replies=recent("trials/**/reply.json"),
        specialist_handoffs=recent("agent_trace/handoffs/*.json"),
    )


def continuation(root, job, jid, run):
    """Checkpoint references are leads to verify, never authority to repeat a motion."""
    restore = run / "supervisor-inbox/simulator-restore.json"
    return {
        "simulator_restore": read_json(restore) if restore.is_file() else None,
        "job": jid,
        "assignment": job["packet"],
        "action": job.get("working_on"),
        "unreported_action_evidence": action_evidence(run, job),
        "checkpoint_coverage": coverage(run, job.get("activity", []), job.get("recovered_checkpoints")),
        "shared_base": job.get("product_base"),
        "frozen_l5_product": job.get("l5_product"),
        "l5_event": job.get("l5_event"),
        "l5_ended": job.get("l5_ended", False),
        "rework": job.get("rework"),
        "interruption": job.get("host_interruption"),
        "completed_actions": [
            e["reference"]
            for e in job.get("activity", [])
            if e["kind"] == "action_completed"
        ],
        "checkpoints": sorted(
            str(p.relative_to(run))
            for p in run.glob("host*/checkpoints/*/checkpoint.json")
        ),
        "planner_results": sorted(
            str(p.relative_to(run)) for p in run.glob("planner-runs/*/result.json")
        ),
        "pending_events": sorted(
            p.name
            for p in (run / "supervisor-outbox").glob("*.json")
            if p.name not in job.get("events", {})
        ),
        "pending_reviews": sorted(
            p.name
            for p in (root / "verified-replays" / jid).glob("*.json")
            if "review/" + p.name not in job.get("events", {})
        ),
    }


def relay_env(root):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"CODEX_THREAD_ID", "ROBOEDEN_STAGE", "ROBOEDEN_TRACE_RUN"}
    }
    if (root / "runtime-pin").is_dir():
        env["ROBOEDEN_SUPERVISOR_RUNTIME"] = str(root / "runtime-pin")
    return env


def launch(root, state, jid, run, models, marker):
    job = state["jobs"][jid]
    desktop, isolated = root_threads(
        run, root / job.get("relay_log", "launches/" + run.name + ".jsonl")
    )
    config = read_json(root / state["scene"]["board"] / "dispatch-config.json")
    case = marker.parent
    checkpoint = dict(continuation(root, job, jid, run), incident=case.name)
    write_atomic(case / "checkpoint.json", checkpoint)
    acknowledge(run, "continuation.json", checkpoint)
    prompt = handoff.prepare(case, ROOT, run, config, job["packet"], isolated=isolated)
    argv = [
        shutil.which("codex") or "codex",
        "-a",
        "never",
        "-s",
        "danger-full-access",
        "exec",
        "resume",
        "--json",
        "--ignore-user-config",
        *codex_flags(models["campaign_root"]),
        "-c",
        "features.multi_agent=false",
        "-c",
        "web_search=disabled",
        desktop,
        "--",
        prompt,
    ]
    if desktop is None:
        # No previous thread, isolated work or physical session. Retry only the persisted initial launch.
        original = read_json(root / "relay-starts" / jid / "plan.json")
        argv = [*original["command"][:-1], prompt]
    log = case / "resume.jsonl"
    relay_process.plan(case, argv, log)
    with marker.open("x") as f:
        json.dump(
            {
                "relay": desktop,
                "lead": isolated,
                "time": time.time(),
                "handoff_version": handoff.VERSION,
                "gap_retry": job.get("pending_gap_retry"),
            },
            f,
        )
    proc = relay_process.spawn(case, ROOT, relay_env(root))
    job["recovery_progress"] = progress_key(run, job)
    job["recovery_handoff_version"] = handoff.VERSION
    job.update(
        pid=proc.pid, start_ticks=process_identity(proc.pid), resumed_epoch=time.time()
    )
    mark_launch(root, job, case)
    save(
        root,
        state,
        "same_seat_resume_launched",
        job=jid,
        incident=case.name,
        thread=isolated,
    )


def mark_launch(root, job, case):
    marker = case / "launch-intent.json"
    if marker.is_file() and (key := read_json(marker).get("gap_retry")):
        job["last_gap_retry"] = key
    job.pop("pending_gap_retry", None)
    job["resume_incident"] = case.name
    job["relay_log"] = str(
        Path(read_json(case / "plan.json")["output"]).relative_to(root)
    )
    job.pop("provider_wait", None)
    if request := job.pop("restart_request", None):
        job["last_restart_evidence"] = request["evidence"]["sha256"]


def recover_stalled(root, state, models, *, now=None):
    if (
        not (root / "recovery-policy.json").exists()
        or state["simulation"]
        or (root / "pause.request").exists()
    ):
        return
    policy = read_json(root / "recovery-policy.json")
    now = time.time() if now is None else now
    from . import limits
    from hashlib import sha256

    gpu = read_json(root / "gpu/status.json")
    occupied = {t["lane"] for t in gpu.get("active", []) + gpu.get("queued", [])}
    path = root / "recovery-alerts.json"
    alerts = read_json(path)["alerts"] if path.is_file() else {}
    for jid, job in state["jobs"].items():
        if job.get("status") in {"paused", "accepted"}:
            continue
        held = root / "gpu/paused" / sha256(job["task"].encode()).hexdigest()
        if (
            held.exists()
            or (lane(root, state, job) / "supervisor-inbox/task-paused.json").exists()
        ):
            continue
        if jid not in policy.get("enabled_jobs", state["jobs"]):
            continue
        if (
            job["status"] == "launch_pending"
            or job["status"] == "active"
            and not job.get("start_ticks")
        ) and alerts.get(jid, {}).get("reason") == "unconfirmed_launch":
            if alerts[jid].get("eligible_at", 0) > now:
                continue
            pending = job.get("resume_incident")
            folder = (
                root / "recovery" / jid / pending
                if pending
                else root / "relay-starts" / jid
            )
            if (folder / "plan.json").is_file():
                owner = folder / "owner.json"
                if owner.is_file():
                    record = read_json(owner)
                    job.update(
                        status="active", pid=record["pid"], start_ticks=record["ticks"]
                    )
                    save(root, state, "launch_reconciled", job=jid)
                elif not (folder / "recovery-attempt").exists():
                    (folder / "recovery-attempt").touch(exist_ok=False)
                    relay_process.spawn(folder, ROOT, relay_env(root))
            continue
        if job["status"] != "active" or not job.get("start_ticks"):
            continue
        run = lane(root, state, job)
        if (run / "supervisor-inbox/task-paused.json").exists() or (
            run / "supervisor-inbox/pause-stop.json"
        ).exists():
            continue
        if (root / "recovery" / jid / "disabled").exists():
            continue
        try:
            gate = root / "gpu/restarting" / sha256(job["task"].encode()).hexdigest()
            alert = alerts.get(jid)
            requested = (
                job.get("restart_request", {}).get("ticks") == job["start_ticks"]
            )
            if requested:
                alert = {"reason": "lead_requested", "relay_ticks": job["start_ticks"]}
            if gate.exists() and read_json(gate).get("incident") == str(
                job["start_ticks"]
            ):
                alert = {
                    "reason": "restart_in_progress",
                    "relay_ticks": job["start_ticks"],
                }
            if not alert or alert["relay_ticks"] != job["start_ticks"]:
                continue
            blocked = job["task"] in gpu.get("blocked", [])
            quota_due = None
            if not blocked and not relay_alive(job):
                quota_due = quota_retry(root, state, jid, run, now)
                if quota_due is False:
                    continue
            if alert.get("eligible_at", 0) > now:
                continue
            edit = state["scene"].get("model_edit")
            if relay_alive(job) and edit and edit["owner"] != jid:
                continue  # Waiting for the owner to publish a shared model is legitimate.
            stop = run / "supervisor-inbox/recovery-stop.json"
            if limits.check(root, state, job, run, limits.settings(root)):
                continue
            case = root / "recovery" / jid / str(job["start_ticks"])
            marker = case / "launch-intent.json"
            if marker.exists():
                owner = case / "owner.json"
                if owner.exists():
                    record = read_json(owner)
                    job.update(
                        pid=record["pid"],
                        start_ticks=record["ticks"],
                        resumed_epoch=record["epoch"],
                        recovery_progress=progress_key(run, job),
                        recovery_handoff_version=read_json(marker).get(
                            "handoff_version", 1
                        ),
                    )
                    mark_launch(root, job, case)
                    save(root, state, "resume_reconciled", job=jid)
                elif (not relay_alive(job) and not blocked and job["task"] not in occupied
                      and not (case / "recovery-attempt").exists()):
                    # A worker may die between persisting intent and spawning the relay.
                    # Even if the first helper is slow, only one atomic exec claim can win.
                    (case / "recovery-attempt").touch(exist_ok=False)
                    relay_process.spawn(case, ROOT, relay_env(root))
                continue
            if (
                not blocked
                and not requested
                and not quota_due
                and job.get("recovery_progress") == progress_key(run, job)
                and not (not relay_alive(job) and approved(root, jid, job))
                and not (
                    job.get("recovery_handoff_version", 1) < handoff.VERSION
                    and not relay_alive(job)
                    and root_threads(run, root / "launches" / (run.name + ".jsonl"))[1]
                    is None
                )
            ):
                key = None if relay_alive(job) else gap_retry_key(run, job)
                if key is None or key == job.get("last_gap_retry"):
                    raise ValueError(
                        "No new verified work after the previous continuation; operator review required"
                    )
                job["pending_gap_retry"] = key
            if alert["reason"] == "lane_blocked" and not blocked and relay_alive(job):
                continue
            if job["task"] in occupied and not blocked:
                continue  # A queued command or an unexpired physical lease is not a reason to stop it.
            if blocked:
                ticket = next(t for t in gpu["active"] if t["lane"] == job["task"])
                if not (root / "gpu/reconciled" / (ticket["lease"] + ".json")).exists():
                    try:
                        proof = interrupted_replay(root, state, jid, run, ticket)
                    except FileNotFoundError:
                        from .simulator_retirement import freeze
                        proof = freeze(root, state, jid, run, ticket)
                    write_atomic(
                        root / "gpu/reconciled" / (ticket["lease"] + ".json"), proof
                    )
                    acknowledge(
                        run,
                        "host-recovery.json",
                        {
                            "status": proof.get("disposition", "idle_verified"),
                            "lease": ticket["lease"],
                            "next": "Wait for the broker to release this lane; inspect verified observations before continuing. This is not an acceptance verdict.",
                        },
                    )
                continue  # Wait for broker acknowledgment before closing a live Lead.
            if relay_alive(job):
                if not gate.exists():
                    from .stall_watch import last_activity

                    if (
                        alert["reason"] == "no_recent_work"
                        and now - last_activity(run, job) < policy["stall_seconds"]
                    ):
                        continue
                    write_atomic(gate, {"incident": case.name, "job": jid})
                    continue  # Give concurrent admissions time to settle; recheck the broker next cycle.
                if (run / "session.json").is_file():
                    snapshot(run)
                acknowledge(
                    run,
                    stop.name,
                    {"kind": "restart_at_idle_boundary", "incident": case.name},
                )
                continue
            try:
                idle = quiet(run, job)
            except PermissionError:
                # Optional, recent same-incident attestation from the enclosing trusted host.
                path = case / "host-idle.json"
                if not path.is_file():
                    raise
                att = read_json(path)
                idle = (
                    att["job"] == jid
                    and att["old_relay"] == [job["pid"], job["start_ticks"]]
                    and 0 <= time.time() - att["checked_at"] < 45
                    and att.get("idle") is True
                )
                if idle and (run / "session.json").exists():
                    snapshot(run)
            if not idle:
                continue
            case.mkdir(parents=True, exist_ok=True)
            if stop.exists() and read_json(stop).get("incident") == case.name:
                stop.unlink()
            if gate.exists() and read_json(gate).get("incident") == case.name:
                gate.unlink()
            if not (root / "pause.request").exists():
                launch(root, state, jid, run, models, marker)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            write_atomic(
                root / "recovery" / jid / "unresolved.json",
                {"reason": str(exc), "time": now},
            )
