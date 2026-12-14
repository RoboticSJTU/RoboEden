"""Give each development seat capacity for one finite GPU phase; each lane remains exclusive."""

from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
import shutil
import subprocess
import sys
import time

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from .store import scene_data

RUNTIME = Path(__file__).resolve().parents[1] / "execution"


def ensure_broker(root, state):
    if state["simulation"]:
        return
    base = root / "gpu"
    owner = base / "owner.json"
    if owner.exists():
        record = read_json(owner)
        if record["ticks"] and process_identity(record["pid"]) == record["ticks"]:
            return
    tokens = base / "tokens.json"
    if not tokens.exists():
        write_atomic(
            tokens,
            {
                t["name"]: token_urlsafe(32)
                for t in scene_data(root, state, state["scene"]["id"])["graph"]["tasks"]
            },
        )
        tokens.chmod(0o600)
    ready = base / "ready.json"
    before = ready.stat().st_mtime_ns if ready.exists() else 0
    port = read_json(ready)["port"] if before else 0
    with (base / "broker.log").open("ab") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(RUNTIME / "gpu_lease.py"),
                "serve",
                "--quarantine-orphans",
                "--tokens",
                str(tokens),
                "--state-dir",
                str(base),
                "--seats",
                str(state["scene"]["seats"]),
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    write_atomic(owner, dict(pid=proc.pid, ticks=process_identity(proc.pid)))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ValueError(
                "GPU broker refused startup; inspect original lease before recovery"
            )
        if ready.exists() and ready.stat().st_mtime_ns != before:
            return
        time.sleep(0.1)
    raise RuntimeError("GPU broker did not report ready")


def install_lease(root, job, run):
    name = job["task"]
    owner = read_json(root / "gpu/owner.json")
    if not owner["ticks"] or process_identity(owner["pid"]) != owner["ticks"]:
        raise ValueError("Cannot launch a physical lead without a live GPU broker")
    settings = read_json(root / "gpu/ready.json")
    write_atomic(
        run / "gpu_lease.json",
        dict(**settings, lane=name, token=read_json(root / "gpu/tokens.json")[name]),
    )
    (run / "gpu_lease.json").chmod(0o600)
    (run / "dispatch").mkdir(exist_ok=True)
    write_atomic(root / "gpu/lanes" / sha256(name.encode()).hexdigest(), {"run": str(run.resolve())})
    for name in ("gpu_lease.py", "stage_phase.py", "offline_idle.py"):
        shutil.copyfile(RUNTIME / name, run / "dispatch" / name)
