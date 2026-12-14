"""Run the persistent single-scene supervisor and its independent watchdog."""

import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from fcntl import flock, LOCK_EX, LOCK_NB

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.task_imagination.infra.model_config import load_models
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from .events import receive, lane
from .limits import check, settings
from .leads import dispatch
from .monitor import publish
from .planning import schedule
from .store import init
from .watchdog import audit, investigate
from .resources import ensure_broker
from . import dashboard_server, worker_owner


@contextmanager
def exclusive(path):
    with path.open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        yield


def heartbeat(root, phase, timeout):
    write_atomic(
        root / "worker.json",
        dict(
            pid=os.getpid(),
            ticks=process_identity(os.getpid()),
            epoch=time.time(),
            phase=phase,
            timeout=timeout,
        ),
    )


def cycle(root, models):
    state = read_json(root / "state.json")
    heartbeat(root, "read_lead_feedback", 640)
    receive(root, state, models)
    from .recovery import recover_stalled
    recover_stalled(root, state, models)
    publish(root, state)
    if (root / "drain.json").is_file():
        targets = read_json(root / "drain.json")["jobs"]
        if not targets or any(state["jobs"].get(k, {}).get("task") != task for k, task in targets.items()):
            raise ValueError("Drain targets must match existing assignments")
        if all(state["jobs"][k]["status"] == "accepted" and state["jobs"][k].get("published_product") for k in targets):
            write_atomic(root / "pause.request", {"reason": "All drain targets accepted and published", "jobs": targets})
        heartbeat(root, "draining", 60)
        return
    heartbeat(root, "investigate", 640)
    investigate(root, state, models)
    heartbeat(root, "schedule", 640)
    schedule(root, state, models)
    if not (root / "pause.request").exists():
        heartbeat(root, "dispatch", 60)
        dispatch(root, state, models)
    publish(root, state)
    heartbeat(root, "idle", 60)


def worker(root, model_config, once):
    with exclusive(root / "worker.lock"), ExitStack() as locks:
        state = read_json(root / "state.json")
        if not state["simulation"]:
            # Block another supervisor or a legacy dispatcher from owning these boards.
            locks.enter_context(
                exclusive(root / state["scene"]["board"] / "dispatch.lock")
            )
        while not (root / "pause.request").exists():
            try:
                ensure_broker(root, state)
                cycle(root, load_models(model_config))
            except Exception as err:
                heartbeat(root, "error", 60)
                write_atomic(
                    root / "last-error.json",
                    dict(epoch=time.time(), type=type(err).__name__, error=str(err)),
                )
                if once:
                    raise
                time.sleep(15)
            if once:
                return
            time.sleep(5)


def serve(root, model_config, bind, port, review_seconds=600):
    """Watchdog owns the worker; it can recover it even during a blocked model call."""
    with exclusive(root / "guardian.lock"):
        write_atomic(root / "review-policy.json", {"interval_seconds": review_seconds})
        publish(root, read_json(root / "state.json"))
        dashboard_port = dashboard_server.ensure(root, bind, port)
        argv = [sys.executable, "-B", "-m", __package__, "worker", str(root)]
        if model_config:
            argv += ["--model-config", str(model_config)]
        print(f"http://{bind}:{dashboard_port}/", flush=True)
        child = None
        adopted = None
        due = 0
        next_inspection = 0

        def stop():
            worker_owner.stop_adopted(root, adopted)
            if child and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()

        try:
            while not (root / "pause.request").exists():
                if child is None or child.poll() is not None:
                    # Leads run in different sessions. Do not replay jobs when a worker restarts.
                    adopted = worker_owner.owner(root)
                    if adopted is None and not worker_owner.busy(root):
                        child = subprocess.Popen(argv, start_new_session=True)
                # Budget enforcement must not wait behind a ranking/model request.
                latest = read_json(root / "state.json")
                limits = settings(root)
                for j in latest["jobs"].values():
                    if j["status"] in ("active", "paused"):
                        check(root, latest, j, lane(root, latest, j), limits)
                now = time.time()
                from .stall_watch import inspect
                if now >= next_inspection:
                    inspect(root, latest, now)
                    next_inspection = now + 10
                if now >= due:
                    report = audit(root, now=now, interval=review_seconds)
                    if report["checks"][0]["status"] == "overdue":
                        stop()
                    due = now + review_seconds
                time.sleep(3)
        finally:
            stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("root", type=Path)
    p.add_argument("board", type=Path)
    p.add_argument("--seats", type=int, choices=(1, 2, 3))
    p.add_argument("--simulation", action="store_true")
    for cmd in ("serve", "dashboard", "worker", "once", "audit"):
        p = sub.add_parser(cmd)
        p.add_argument("root", type=Path)
        p.add_argument("--model-config", type=Path)
        if cmd == "serve":
            p.add_argument("--review-seconds", type=int, choices=range(60, 3601), metavar="SECONDS", default=600)
        if cmd in ("serve", "dashboard"):
            p.add_argument("--bind", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8082)
    a = parser.parse_args(argv)
    root = a.root.resolve()
    if a.cmd == "init":
        init(root, a.board, a.seats, a.simulation)
        publish(root, read_json(root / "state.json"))
    elif a.cmd == "serve":
        serve(root, a.model_config, a.bind, a.port, a.review_seconds)
    elif a.cmd == "dashboard":
        dashboard_server.listen(root, a.bind, a.port)
    elif a.cmd == "audit":
        audit(root)
    else:
        worker(root, a.model_config, a.cmd == "once")
