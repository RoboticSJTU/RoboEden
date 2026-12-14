"""Park the single private grasp worker left behind by an interrupted simulator L5."""

import os
import re
import time
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from contextlib import ExitStack

from roboeden.stages.skill_learning.edge_io import read_json


def remaining(lease, tick):
    marker = f"ROBOEDEN_GPU_PHASE={lease}".encode()
    live = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if (
                proc.stat().st_uid == os.getuid()
                and int(fields[19]) >= tick
                and fields[0] not in ("Z", "X")
                and marker in (proc / "environ").read_bytes().split(b"\0")
            ):
                live.append((proc, fields[19]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return live


def park(root, run, ticket, tick, final_observation):
    from roboeden_inference_runtime.client import RuntimeClient
    from roboeden_runtime.observation import RobotSessionClient

    gpu = read_json(root / "gpu/status.json")
    register = read_json(root / "gpu/replays" / (ticket["lease"] + ".json"))
    if (
        ticket not in gpu["active"]
        or ticket["lane"] not in gpu["blocked"]
        or register["ticket"] != ticket
        or register["status"] != "interrupted"
    ):
        raise ValueError("Replay lease is not quarantined")
    live = remaining(ticket["lease"], tick)
    if not live:
        return
    if len(live) != 1:
        raise ValueError("Replay still has multiple live processes")
    proc, _ = live[0]
    argv = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    if (
        len(argv) != 4
        or argv[1:3] != ["-m", "roboeden_inference_runtime.worker"]
        or not re.fullmatch(r"/tmp/roboeden-inference-[0-9]+/[a-f0-9]+", argv[3])
    ):
        raise ValueError("Not the detached inference worker")
    info = read_json(run / "session.json")
    control = Path(info["control_output"]).resolve(strict=True)
    logs = Path(info["log_directory"]).resolve(strict=True)
    if (
        control.parent.parent != run
        or control.name != "control"
        or logs != run / "host/control/logs"
    ):
        raise ValueError("Unexpected controller identity")
    host = read_json(control.parent / "host.json")
    if host.get("backend") != "simulation" or host["owner"] != info["owner"]:
        raise ValueError("Replay does not belong to this simulator generation")
    fs = proc / "root"
    directory = fs / argv[3][1:]
    if read_json(directory / "spec.json")["model"] != "grasping":
        raise ValueError("Not a grasp inference worker")
    nspid = next(
        row.split()[-1]
        for row in (proc / "status").read_text().splitlines()
        if row.startswith("NSpid:")
    )
    with ExitStack() as locks:
        for parent in sorted({control, logs.parent}):
            flock(
                locks.enter_context((parent / ".controller.lock").open("rb")),
                LOCK_EX | LOCK_NB,
            )
        ipc = fs / Path(info["ipc_directory"]).relative_to("/") / "bridge.sock"
        observer = RobotSessionClient(ipc, info["bridge_token"])
        if observer.get_observation().extras["observation_id"] != final_observation:
            raise ValueError("Live observation disagrees with final replay receipt")
        client = RuntimeClient(directory, timeout_s=5)
        try:
            status = client.status()
            if (
                str(status["pid"]) != nspid
                or status["model"] != "grasping"
                or remaining(ticket["lease"], tick) != live
            ):
                raise ValueError("Private worker identity changed")
            client.stop()  # Authenticated cooperative shutdown, never terminate the simulator.
        finally:
            client.close_client()
    deadline = time.monotonic() + 5
    while remaining(ticket["lease"], tick) and time.monotonic() < deadline:
        time.sleep(0.1)
