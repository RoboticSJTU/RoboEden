"""Adopt only a scheduler that still owns this campaign's exclusive worker lock."""

from fcntl import flock, LOCK_EX, LOCK_NB
import os
from pathlib import Path
import signal
import time

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import read_json


def busy(root):
    with (root / "worker.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return True
    return False


def owner(root):
    beat = root / "worker.json"
    if not beat.exists():
        return None
    record = read_json(beat)
    pid, ticks = record.get("pid"), record.get("ticks")
    if not ticks or type(pid) is not int or pid <= 1 or process_identity(pid) != ticks:
        return None
    proc = Path("/proc") / str(pid)
    try:
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        module = b"roboeden.stages.skill_learning.supervisor"
        i = next(n for n, arg in enumerate(argv) if arg in (module, b"stages.skill_learning.supervisor", b"support.task_design.supervisor"))
        if argv[i + 1:i + 3] != [b"worker", os.fsencode(root)] or os.getpgid(pid) != pid:
            return None
        st = (root / "worker.lock").stat()
        for fd in (proc / "fd").iterdir():
            try:
                item = fd.stat()
            except FileNotFoundError:
                continue
            if (item.st_dev, item.st_ino) != (st.st_dev, st.st_ino):
                continue
            lines = (proc / "fdinfo" / fd.name).read_text().splitlines()
            if any(line.startswith("lock:") and line.split()[2:6] == ["FLOCK", "ADVISORY", "WRITE", str(pid)] for line in lines):
                return pid, ticks
    except (ValueError, OSError, StopIteration):
        return None
    return None


def stop_adopted(root, identity):
    if identity is None or owner(root) != identity:
        return
    pid, ticks = identity
    try:
        os.killpg(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while process_identity(pid) == ticks and time.monotonic() < deadline:
            time.sleep(.1)
        if owner(root) == identity:
            os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
