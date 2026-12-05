"""Positive proof for releasing one interrupted recorded-plan lease, never a live replay."""

from contextlib import ExitStack
from fcntl import LOCK_EX, LOCK_NB, flock
import json
import os
from pathlib import Path
import re
import time


def output_argument(command):
    """Recognize the actual recorded-input CLI, not the freely chosen phase name."""
    if (
        len(command) < 9
        or Path(command[0]).name not in {"python", "python3"}
        or command[1] != "-B"
        or Path(command[2]).resolve() != Path.cwd() / "dispatch/stage_phase.py"
        or command[3:5] != ["command", "--"]
    ):
        return None
    sub = command[5:]
    if sub[:1] == ["env"]:
        sub = sub[1:]
        while sub and sub[0].startswith("PYTHONPATH="):
            sub = sub[1:]
    if (
        len(sub) < 8
        or Path(sub[0]).name not in {"python", "python3"}
        or sub[1:3] != ["-B", "-m"]
    ):
        return None
    module, sub = sub[3], sub[4:]
    if module == "agent_generated.video_validation":
        if sub[:1] == ["--bundle"]:
            sub = sub[2:]
        if sub[:1] != ["plan"]:
            return None
    elif module == "agent_generated.development_validation.plan_rim_vessel":
        # This diagnostic only plans from a saved frame and checkpoint.
        if len(sub) != 6 or sub[2] not in {"grasp_upright_round_rim", "nest_held_bowl"} or sub[4] != "--output":
            return None
    else:
        return None
    if sub.count("--output") != 1 or sub[-1] == "--output":
        return None
    value = sub[sub.index("--output") + 1]
    return value if re.fullmatch(r"[\w./-]{1,320}", value) else None


def read(path):
    return json.loads(path.read_bytes())


def phase_gone(lease, earliest_tick):
    marker = f"ROBOEDEN_GPU_PHASE={lease}".encode()
    for p in Path("/proc").glob("[0-9]*"):
        try:
            stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
            if (
                p.stat().st_uid != os.getuid()
                or int(stat[19]) < earliest_tick
                or stat[0] in {"Z", "X"}
            ):
                continue
            if marker in (p / "environ").read_bytes().split(b"\0"):
                return False
        except (FileNotFoundError, ProcessLookupError):
            continue
    return True


def snapshot(run):
    """Identify the host and all controller activity under its nonblocking idle lock."""
    session_file = run / "session.json"
    info = read(session_file)
    control, logs = (
        Path(info[k]).resolve(strict=True) for k in ("control_output", "log_directory")
    )
    if not (
        control.parent.parent == run
        and control.name == "control"
        and logs.is_relative_to(run)
        and logs.name == "logs"
        and logs.parent.name == "control"
    ):
        raise ValueError("Unexpected controller paths")
    with ExitStack() as stack:
        for parent in {control, logs.parent}:
            lock = stack.enter_context((parent / ".controller.lock").open("rb"))
            flock(lock, LOCK_EX | LOCK_NB)
        activity = {}
        for p in logs.iterdir():
            if p.is_dir():
                receipt = read(p / "result.json")
                if (
                    receipt.get("action_id") != p.name
                    or receipt.get("command_outcome_unknown") is not False
                    or not receipt.get("finished_at")
                ):
                    raise ValueError("Unresolved controller action")
            st = p.stat()
            activity[p.name] = (st.st_ino, st.st_size, st.st_mtime_ns)
        return (session_file.read_bytes(), activity)


class Proof:
    def __init__(self, run, relative):
        if Path(relative).is_absolute():
            raise ValueError("Expected a lane-relative output")
        self.run = run.resolve(strict=True)
        self.output = (self.run / relative).resolve()
        if not self.output.is_relative_to(self.run) or self.output.exists():
            raise ValueError("Expected new offline output in this lane")
        self.earliest_tick = (
            int(time.clock_gettime(time.CLOCK_BOOTTIME) * os.sysconf("SC_CLK_TCK")) - 1
        )
        self.before = snapshot(self.run)

    def verified(self, lease):
        result = self.output / "result.json"
        if result.resolve(strict=True) != result or not phase_gone(
            lease, self.earliest_tick
        ):
            return False
        count = read(result).get("execution_submissions")
        return type(count) is int and count == 0 and self.before == snapshot(self.run)
