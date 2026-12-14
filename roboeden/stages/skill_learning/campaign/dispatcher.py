"""Keep a prepared Stage 3 campaign staffed with compatible work."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from roboeden.stages.task_imagination.infra.model_config import codex_flags, load_models
from roboeden.services.prompts import render_prompt

from .assignment import prepare_assignment
from .queue import choose_ready_task, live_ranking
from roboeden.stages.skill_learning.feedback.progress import review_progress
from .continuation import continuation_choice, prepare_continuation, reactivate
from roboeden.stages.skill_learning.edge_io import inside, read_json, write_atomic
from roboeden.stages.skill_learning.execution.stage_phase import controller_no_motion
from roboeden.stages.skill_learning.feedback.acceptance import REPLAY_PENDING, slot_plan, whole_task_acceptance
from roboeden.stages.skill_learning.feedback.feasibility import stopped_tasks


REPOSITORY = Path(__file__).resolve().parents[4]
RUNS = REPOSITORY / "runs/task_development"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def process_inventory():
    ticks, writers = set(), set()
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            fields = (process / "stat").read_text().rsplit(") ", 1)[1].split()
            if fields[0] == "Z":
                continue
            ticks.add(fields[19])
            if process.stat().st_uid == os.getuid():
                stdout = Path(os.readlink(process / "fd/1"))
                if stdout.is_absolute() and stdout.suffix == ".jsonl":
                    writers.add(stdout)
        except (OSError, IndexError):
            continue
    return ticks, writers


def released(slot, ticks, writers, gate, now):
    if slot["phase"] == "vacant" or now < slot["deadline"] or Path(slot["log"]) in writers:
        return False
    for path in Path(slot["run"]).glob("host*/host.json"):
        host = read_json(path)
        if str(host.get("owner", {}).get("start_ticks")) in ticks:
            return False
    holds = [gate.get("current") or {}, *gate.get("queued", [])]
    return all(lease.get("lane") != slot["seat"] for lease in holds)


def failure_info(run, plan):
    latest = max((run / "edge-attempts").glob("*.json"), key=lambda file: file.stat().st_mtime, default=None)
    if latest is None:
        return None, "Session exited before a trial was published"
    attempt = read_json(latest)
    if attempt["status"] == "accepted":
        return None, REPLAY_PENDING
    evidence = str(latest.relative_to(run))
    if not attempt.get("action_receipt"):
        source = attempt.get("source_assessment")
        if not source:
            return None, evidence
        try:
            verdict = read_json(inside(run, source))["result"]["verdict"]
        except (KeyError, OSError, TypeError, ValueError):
            return None, evidence
        if verdict not in {"fail", "uncertain"}:
            return None, evidence
    edge = next((edge for edge in plan["edges"] if edge["edge_id"] == attempt["edge_id"]), {})
    return edge.get("canonical_id"), evidence


def close_slot(board, state, slot, *, proof=None):
    assignments_path = board / "assignments.json"
    assignments = read_json(assignments_path)
    task, run = slot["task"], Path(slot["run"])
    plan = slot_plan(slot)
    proof = proof or whole_task_acceptance(run, plan)
    assignments["active_tasks"] = [name for name in assignments["active_tasks"] if name != task]
    blockers = assignments.setdefault("blocked_edges", {})
    if proof:
        assignments["accepted_tasks"] = sorted(set(assignments["accepted_tasks"]) | {task})
        assignments["blocked_tasks"] = [name for name in assignments.get("blocked_tasks", []) if name != task]
        if not slot.get("continuation"):
            blockers.pop(task, None)
        reason = proof
    else:
        edge, reason = failure_info(run, plan)
        assignments["blocked_tasks"] = sorted(set(assignments.get("blocked_tasks", [])) | {task})
        if edge is not None:
            previous = blockers.get(task)
            if previous is not None and previous != edge:
                assignments["earlier_blocked_edges"] = sorted(set(assignments.get("earlier_blocked_edges", ()))
                                                             | {previous})
            blockers[task] = edge
    assignments["reserved_edges"] = sorted({edge for task in assignments["assigned"]
        if task["task"] in assignments["active_tasks"] for edge in task.get("development_path", task["path"])})
    write_atomic(assignments_path, assignments)
    slot.update(phase="vacant", outcome="accepted" if proof else "blocked", reason=reason)
    state["history"].append(dict(event="closed", task=task, seat=slot["seat"], outcome=slot["outcome"],
                                 reason=reason, continuation=slot.get("continuation"), time=timestamp()))


def reconcile_closed_acceptance(board, state):
    assigned = read_json(board / "assignments.json")
    blocked = set(assigned.get("blocked_tasks", ())) - set(assigned["active_tasks"]) - stopped_tasks(board)
    current = {slot["task"] for slot in state["slots"]}
    historical = {event["task"]: event for event in state["history"]
                  if event["event"] == "closed" and event["task"] in blocked - current}
    for entry in assigned["assigned"]:
        task = entry["task"]
        if task not in historical:
            continue
        previous = historical[task]
        run = (board / entry["run"]).resolve()
        slot = dict(task=task, run=str(run), seat=previous["seat"], continuation=previous.get("continuation"))
        proof = whole_task_acceptance(run, slot_plan(slot))
        if proof:
            close_slot(board, state, slot, proof=proof)


def compatible_choice(board, ranking, assignments, run_prefix):
    if "candidates" not in ranking:
        ranking = live_ranking(board, ranking, assignments)
    job, mode = choose_ready_task(board, ranking, available=lambda row:
                                  not (RUNS / f"{run_prefix}-s{row['terminal']}").exists())
    if job:
        job["terminal"] = ranking["candidates"][job["task"]]["terminal"]
    return job, mode


def known_no_motion_failure(run, phase, start, lease=None, end=None):
    if phase == "host-start" or "-host-" in phase:
        for path in run.glob("*host-console.log"):
            if path.stat().st_mtime >= start - 1:
                tail = path.read_text()[-2500:]
                if ("roboeden_runtime/hosting/session.py" in tail
                        and tail.rstrip().endswith("RuntimeError: A host already owns this session file.")):
                    return True
    if phase == "host-start" and lease and not (run / "session.json").exists():
        timeout = run / "host/startup-failure.json"
        if (timeout.is_file() and timeout.stat().st_mtime >= start - 1
                and read_json(timeout) == dict(lease=lease, cause="readiness_timeout", host_exited=True)):
            return not any(run.glob("host/control/logs/*/result.json"))
    if re.fullmatch(r"E\d+-source", phase, re.IGNORECASE):
        for path in run.glob("trials/*/source-phase.log"):
            if path.stat().st_mtime >= start - 1:
                tail = path.read_text()[-2500:]
                if ("agent_generated/task_planner/run.py" in tail and "from .transport import AppServer" in tail
                        and "ImportError: attempted relative import with no known parent package" in tail):
                    logs = run / "host/control/logs"
                    return not any(file.stat().st_mtime >= start - 1 for file in logs.glob("*/result.json"))
    if end is not None and re.fullmatch(r"E\d+-[a-z0-9_.-]+", phase, re.IGNORECASE):
        logs = [path for path in run.glob("host*/control/logs") if path.is_dir()]
        return controller_no_motion(logs, start, end) is not None
    return False


def recover_broker(status_path, gate, slots, restart_command):
    current = gate.get("current")
    if not restart_command or not current or gate["queued"]:
        return False
    slot = next((entry for entry in slots if entry["seat"] == current["lane"]), None)
    if slot is None or not slot.get("run"):
        return False
    events_path = status_path.with_name("events.jsonl")
    with events_path.open("rb") as stream:
        offset = max(0, events_path.stat().st_size - 16000)
        stream.seek(offset)
        if offset:
            stream.readline()
        events = [json.loads(line) for line in stream]
    last = next((event for event in reversed(events) if event.get("lease") == current["lease"]), {})
    if (last.get("event"), last.get("lease"), last.get("reason")) != (
        "blocked", current["lease"], "Command exited with status 1"
    ):
        return False
    start = next((event["time"] for event in reversed(events)
                  if event.get("lease") == current["lease"] and event["event"] == "started"), None)
    if start is None:
        return False
    with ExitStack() as locks:
        for resident in slots:
            if not resident.get("run"):
                continue
            run = Path(resident["run"])
            for file in (run / "session.lock", *run.glob("host*/control/.controller.lock")):
                if file.is_file():
                    handle = locks.enter_context(file.open("a"))
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return False
        gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                      text=True, timeout=8)
        for pid in gpu.splitlines():
            if not pid.isdecimal():
                continue
            process = Path("/proc") / pid
            try:
                directory = (process / "cwd").resolve(strict=True)
            except PermissionError:
                if process.stat().st_uid == os.getuid():
                    return False
                continue
            except FileNotFoundError:
                continue
            if directory.is_relative_to(RUNS):
                return False
        if not known_no_motion_failure(Path(slot["run"]), current["phase"], start, current["lease"], last["time"]):
            return False
        subprocess.run(restart_command, cwd=REPOSITORY, check=True, timeout=30)
    return True


def load_config(board, path):
    config = read_json(path)
    for key in ("bundle", "agent_config", "broker_status", "pruning"):
        config[key] = (REPOSITORY / config[key]).resolve(strict=True)
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", config["run_prefix"]):
        raise ValueError("Expected a simple run prefix")
    if "codex_command" not in config:
        config["codex_command"] = ["codex", "-a", "never", "exec", "--json", "-s", "danger-full-access",
                                   *codex_flags(load_models()["campaign_root"])]
    config.setdefault("broker_restart_command", [])
    if config.get("review_seconds", 600) <= 0:
        raise ValueError("The development review interval must be positive")
    config["bootstrap"] = board / "bootstrap"
    return config


def initial_slots(config):
    slots = []
    for entry in config["slots"]:
        if "task" not in entry:
            slots.append(dict(task=None, run=None, log=None, seat=entry["seat"], phase="vacant", deadline=0))
            continue
        run = (REPOSITORY / entry["run"]).resolve(strict=True)
        if not run.is_relative_to(RUNS):
            raise ValueError("Adopt only registered Stage 3 runs from this repository")
        slots.append(dict(task=entry["task"], run=str(run), log=str((REPOSITORY / entry["log"]).resolve()),
                          seat=read_json(run / "gpu_lease.json")["lane"],
                          phase="monitoring", deadline=time.time() + 45))
    seats = {slot["seat"] for slot in slots}
    if len(slots) != len(seats) or not 1 <= len(slots) <= 3:
        raise ValueError("Configure one to three distinct fixed GPU seats")
    return slots


def launch(board, config, state, slot, entry):
    run = (board / entry["run"]).resolve()
    output = config["bootstrap"]
    output.mkdir(exist_ok=True)
    proposal = entry.get("proposal_id")
    name = f"{run.name}-alternate-{proposal[:16]}" if proposal else run.name
    log = output / f"{name}.jsonl"
    startup, resume_root, resume_child = prepare_continuation(entry) if proposal else (run / "startup.md", None, None)
    command = ["python3", "roboeden/services/functions/desktop_start.py", "task_development",
               str(run.relative_to(REPOSITORY)), "--input", str(config["bundle"]),
               "--agent-config", str(config["agent_config"])]
    if resume_child:
        command += ["--resume", resume_child]
    startup_command = shlex.join(command)
    if config.get("codex_path"):
        bin_directory = shlex.quote(str(Path(config["codex_path"]).parent))
        startup_command = f'env PATH={bin_directory}:"$PATH" {startup_command}'
    invocation = startup_command + " < " + shlex.quote(str(startup.relative_to(REPOSITORY)))
    prompt = render_prompt("stage3/trusted-root.md.j2", invocation=invocation,
                           payload=startup.read_text(encoding="utf-8").rstrip("\n")) + "\n"
    prompt_path = output / f"{name}.md"
    prompt_path.write_text(prompt)
    process = None
    if not log.exists():
        env = os.environ.copy()
        for key in ("CODEX_THREAD_ID", "ROBOEDEN_STAGE", "ROBOEDEN_TRACE_RUN"):
            env.pop(key, None)
        try:
            cli = [*config["codex_command"], "-C", str(REPOSITORY)]
            if resume_root:
                cli += ["resume", resume_root]
            with prompt_path.open() as stdin, log.open("xb") as stdout, log.with_suffix(".stderr").open("ab") as stderr:
                process = subprocess.Popen([*cli, "-"], cwd=REPOSITORY,
                                           env=env, stdin=stdin, stdout=stdout, stderr=stderr, start_new_session=True)
        except OSError:
            log.unlink(missing_ok=True)
            raise
    if proposal:
        redesign = entry.get("redesign")
        reactivate(board, entry["task"], redesign["route"]["path"] if redesign else None)
    slot.update(task=entry["task"], run=str(run), log=str(log), phase="monitoring", continuation=proposal,
                deadline=time.time() + 90, reason="")
    state["history"].append(dict(event="resumed_alternate_route" if proposal else "launched", task=entry["task"],
                                 seat=slot["seat"], proposal=proposal, replan=entry.get("redesign", {}).get("version"),
                                 time=timestamp()))
    write_atomic(board / "dispatch-status.json", state)
    return process


def run_dispatch(board, config, *, poll=5, once=False):
    state_path = board / "dispatch-status.json"
    with (board / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read_json(state_path) if state_path.exists() else dict(slots=initial_slots(config), history=[])
        capacity = min(3, read_json(board / "campaign.json")["max_active_tasks"])
        if not 1 <= len(state["slots"]) <= capacity or len({slot["seat"] for slot in state["slots"]}) != len(state["slots"]):
            raise ValueError("The seat count exceeds the campaign capacity")
        processes = []
        while not (board / "pause-continuous-dispatch.request").exists():
            gate = {}
            try:
                processes = [process for process in processes if process.poll() is None]
                ticks, writers = process_inventory()
                gate = read_json(config["broker_status"])
                for slot in state["slots"]:
                    if released(slot, ticks, writers, gate, time.time()):
                        close_slot(board, state, slot)
                        write_atomic(state_path, state)
                reconcile_closed_acceptance(board, state)
                if gate["poisoned"]:
                    state["mode"] = "gpu_awaiting_verified_idle"
                    if recover_broker(config["broker_status"], gate, state["slots"], config["broker_restart_command"]):
                        state["history"].append(dict(event="recovered_verified_idle", time=timestamp(),
                                                     phase=gate["current"]["phase"]))
                        state["mode"] = "restarting_gpu_dispatch"
                else:
                    state["mode"] = "all_seats_assigned"
                    for slot in state["slots"]:
                        if slot["phase"] == "vacant":
                            if slot.get("outcome") == "blocked" and slot.get("run"):
                                proof = whole_task_acceptance(Path(slot["run"]), slot_plan(slot))
                                if proof:
                                    close_slot(board, state, slot, proof=proof)
                            assigned = read_json(board / "assignments.json")
                            continuation, waiting = continuation_choice(board, assigned, state, slot)
                            if continuation:
                                try:
                                    process = launch(board, config, state, slot, continuation)
                                except (ValueError, OSError, KeyError, StopIteration) as error:
                                    slot["continuation_error"] = str(error)
                                    waiting = "alternate_recovery_blocked"
                                else:
                                    slot.pop("continuation_error", None)
                                    if process is not None:
                                        processes.append(process)
                                    continue
                            entry = next((row for row in assigned["assigned"]
                                          if row.get("previous_slot") == slot["task"]
                                          and (slot["task"] is not None or row.get("seat") == slot["seat"])
                                          and row["task"] in assigned["active_tasks"]), None)
                            if entry is None:
                                saved = board / "ranking.json"
                                ranking = live_ranking(board, read_json(saved) if saved.is_file() else {}, assigned)
                                job, mode = compatible_choice(board, ranking, assigned, config["run_prefix"])
                                if job is None:
                                    state["mode"] = waiting or mode
                                    continue
                                run = RUNS / f"{config['run_prefix']}-s{job['terminal']}"
                                entry = prepare_assignment(board, REPOSITORY, config["pruning"], run, ranking, job,
                                                           slot["task"], seat=slot["seat"])
                            process = launch(board, config, state, slot, entry)
                            if process is not None:
                                processes.append(process)
                state["updated_at"] = timestamp()
                state.pop("dispatch_error", None)
                write_atomic(state_path, state)
            except (KeyError, OSError, RuntimeError, StopIteration, TypeError, ValueError, subprocess.SubprocessError) as error:
                state["dispatch_error"] = type(error).__name__
                if once:
                    raise
                state["mode"] = "dispatch_error"
                state["updated_at"] = timestamp()
                write_atomic(state_path, state)
                print(f"Dispatch observation failed: {type(error).__name__}: {error}", flush=True)
            try:
                review_progress(board, state, gate, interval=config.get("review_seconds", 600))
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                if once:
                    raise
                print(f"Progress review failed: {type(error).__name__}: {error}", flush=True)
            if once:
                return
            time.sleep(poll)
        state["mode"] = "paused_by_request"
        write_atomic(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--poll", type=float, default=5)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.poll <= 0:
        parser.error("--poll must be positive")
    board = args.board.resolve(strict=True)
    run_dispatch(board, load_config(board, args.config), poll=args.poll, once=args.once)


if __name__ == "__main__":
    main()
