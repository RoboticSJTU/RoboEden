"""Retire a dead simulation generation without declaring its incomplete action safe or complete."""

from contextlib import ExitStack
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
import os
import json
import re
import shutil

from roboeden.stages.skill_learning.edge_io import digest, read_json, write_atomic
from roboeden.stages.skill_learning.execution.offline_idle import phase_gone
from .contract import evidence


def checkpoint(run, job):
    """Require the latest completed action itself, not merely a matching step number."""
    row = next(
        (a for a in reversed(job["activity"]) if a["kind"] == "action_completed"), None
    )
    if not row:
        raise ValueError("No verified predecessor checkpoint")
    rec_path = evidence(run, row["receipt"])
    rec = read_json(rec_path)
    if (
        rec_path != run / "host/control/logs" / rec["action_id"] / "result.json"
        or rec["status"] != "completed"
        or rec["command_outcome_unknown"] is not False
        or not rec["executions"]
    ):
        raise ValueError("Not a verified executed predecessor")
    for folder in sorted(run.glob("host*/checkpoints/after-" + rec["action_id"])):
        if folder.resolve() != folder or any(p.is_symlink() for p in folder.rglob("*")):
            continue
        manifest = read_json(folder / "manifest.json")
        files = {
            str(p.relative_to(folder)): digest(p)
            for p in folder.rglob("*")
            if p.is_file() and p != folder / "manifest.json"
        }
        if manifest != files or not {"checkpoint.json", "physics.bin"} <= files.keys():
            continue
        cp = read_json(folder / "checkpoint.json")
        if cp["observation_id"] == rec["final_observation_id"]:
            return dict(
                checkpoint=str(folder.relative_to(run)),
                state_id=cp["state_id"],
                source_observation=cp["observation_id"],
                receipt=rec["action_id"],
                manifest_sha256=digest(folder / "manifest.json"),
            )
    raise ValueError("No intact checkpoint bound to the last confirmed action")


def freeze(root, state, jid, run, ticket):
    from .recovery import relay_alive, session_processes

    job = state["jobs"][jid]
    lease = ticket["lease"]
    if (
        not re.fullmatch(r"[0-9a-f]{32}", lease)
        or ticket["lane"] != job["task"]
        or job["status"] != "active"
        or not isinstance(job.get("working_on"), str)
        or (root / "gpu/replays" / (lease + ".json")).exists()
        or (root / "pause.request").exists()
        or (run / "supervisor-inbox/task-paused.json").exists()
    ):
        raise ValueError("Not a recoverable development phase")
    phase = read_json(root / "gpu/phases" / (lease + ".json"))
    gpu = read_json(root / "gpu/status.json")
    if (
        phase["ticket"] != ticket
        or phase["status"] != "interrupted"
        or ticket not in gpu["active"]
        or job["task"] not in gpu["blocked"]
    ):
        raise ValueError("Lease is not the interrupted quarantined generation")
    tick = int(job["start_ticks"])
    if relay_alive(job) or session_processes(run, tick) or not phase_gone(lease, tick):
        raise ValueError("Original sandbox or lease still has live workers")

    hist = run / "retired-simulators" / lease

    def pinned(rel):
        p = run / rel
        if not p.is_relative_to(run) or p.resolve() != p:
            raise ValueError("Untrusted simulator path")
        return p

    pinned(hist.relative_to(run))
    descriptor = run / "session.json"
    info = read_json(descriptor if descriptor.exists() else hist / "session.json")
    control = pinned(Path(info["control_output"]).relative_to(run))
    logs = pinned(Path(info["log_directory"]).relative_to(run))
    if (
        control.parent.parent != run
        or control.name != "control"
        or logs != run / "host/control/logs"
    ):
        raise ValueError("Unexpected simulator log ownership")
    host = read_json(control.parent / "host.json")
    if (
        host["backend"] != "simulation"
        or host["owner"] != info["owner"]
        or host.get("control_output") != str(control)
        or host.get("log_directory") != str(logs)
    ):
        raise ValueError("Retirement is only available for an identified simulator")
    # Namespace-local PID alone is insufficient. The host kernel start tick is
    # shared by PID namespaces; even a coincidental match vetoes retirement.
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if fields[0] not in ("X", "Z") and fields[19] == str(
            info["owner"]["start_ticks"]
        ):
            raise ValueError("Original simulator is not demonstrably gone")

    cp = checkpoint(run, job)
    with ExitStack() as stack:
        for p in sorted(
            {
                run / "session.lock",
                control / ".controller.lock",
                logs.parent / ".controller.lock",
            }
        ):
            flock(stack.enter_context(p.open("rb")), LOCK_EX | LOCK_NB)
        hist.mkdir(mode=0o700, parents=True, exist_ok=True)
        record = hist / "retirement.json"
        if record.exists():
            plan = read_json(record)
        else:
            # Do not cycle indefinitely on the same checkpoint and failed action.
            for prior in (root / "recovery" / jid).glob("retired-*.json"):
                old_plan = read_json(prior)
                if (
                    old_plan["receipt"] == cp["receipt"]
                    and old_plan["action"] == job["working_on"]
                ):
                    raise ValueError(
                        "Repeated retirement at the same verified boundary needs review"
                    )
            new = sorted(
                p.name
                for p in logs.iterdir()
                if p.is_dir() and p.name not in phase["before"]
            )
            if (
                len(new) != 1
                or not re.fullmatch(r"[0-9a-f]{32}", new[0])
                or (logs / new[0] / "result.json").exists()
                or not (logs / new[0] / "events.jsonl").is_file()
            ):
                raise ValueError(
                    "Not a single missing terminal receipt from this phase"
                )
            events = [
                json.loads(line)
                for line in (logs / new[0] / "events.jsonl").read_text().splitlines()
            ]
            if not events or events[-1].get("phase") not in {
                "place_planning",
                "grasp_planning",
                "planning",
            }:
                raise ValueError(
                    "Last observed phase is not a recognized pre-submit planning phase"
                )
            plan = dict(
                **cp,
                lease=lease,
                job=jid,
                action=job["working_on"],
                orphan=new[0],
                old_host=host["owner"],
                outcome="unknown",
                verdict=None,
                output=f"host-resume-retired-{lease[:12]}",
            )
            write_atomic(record, plan)
        if (
            any(plan[k] != v for k, v in cp.items())
            or plan["lease"] != lease
            or plan["job"] != jid
        ):
            raise ValueError("Retirement intent changed")
        # Keep every byte and the original action ID, outside the new active ledger.
        old = pinned(logs.relative_to(run) / plan["orphan"])
        if old.exists():
            if (old / "result.json").exists() or (hist / old.name).exists():
                raise ValueError("Controller evidence changed during retirement")
            old.rename(hist / old.name)
        if not (hist / old.name / "events.jsonl").is_file():
            raise ValueError("Retired controller evidence missing")
        if descriptor.exists():
            if (hist / "session.json").exists():
                raise ValueError("Session changed during retirement")
            descriptor.rename(hist / "session.json")
        # A dead pre-upgrade lane has a run-local copy of the trusted phase wrapper.
        source = Path(__file__).resolve().parents[1] / "execution/stage_phase.py"
        target = pinned(Path("dispatch/stage_phase.py"))
        if digest(target) != digest(source):
            if not (hist / "stage_phase.py").exists():
                shutil.copy2(target, hist / "stage_phase.py")
            temp = target.with_suffix(".upgrade")
            shutil.copy2(source, temp)
            os.replace(temp, target)
        write_atomic(run / "supervisor-inbox/simulator-restore.json", plan)
        write_atomic(root / "recovery" / jid / ("retired-" + lease + ".json"), plan)
        # The broker's receipt refers ONLY to the last confirmed checkpoint. It
        # releases capacity for the next generation, not the unknown action.
        return dict(
            ticket=ticket,
            job=jid,
            receipts=[cp["receipt"]],
            verdict=None,
            disposition="retired_simulator",
            unresolved_action=plan["orphan"],
            checkpoint=cp["checkpoint"],
        )
