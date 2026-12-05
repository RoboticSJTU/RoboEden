"""Run one official Stage 3 host or controller phase under a Stage 3 lease."""

import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime
import fcntl
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path.cwd()
HOST = [sys.executable, "-Bu", "-m", "roboeden_runtime.hosting.host", "--session-file", "session.json"]
NO_HOST = {
    "No robot host session. Start roboeden-skills-host first.",
    "Robot host is no longer running; start a new host session.",
}


def read(path):
    return json.loads(Path(path).read_text())


def require_terminal_receipts(log_directory, started):
    for action in log_directory.iterdir():
        if not action.is_dir() or action.stat().st_mtime < started - 0.25:
            continue
        path = action / "result.json"
        result = read(path) if path.is_file() else {}
        finished = result.get("finished_at")
        if finished and datetime.fromisoformat(finished).timestamp() < started - 0.25:
            continue
        if (result.get("action_id") != action.name or not finished
                or result.get("command_outcome_unknown") is not False):
            raise RuntimeError(f"The controller outcome must be checked for {action.name}")


def controller_no_motion(log_directories, started, ended):
    """Return the exact terminal controller receipt for a known zero-step phase."""
    recent = [path for directory in log_directories for path in directory.iterdir()
              if path.is_dir() and path.stat().st_mtime >= started - 0.25]
    if len(recent) != 1:
        return None
    action = recent[0]
    receipt = action / "result.json"
    if not receipt.is_file() or not (action / "events.jsonl").is_file():
        return None
    result = read(receipt)
    opened = datetime.fromisoformat(result["started_at"]).timestamp()
    finished = datetime.fromisoformat(result["finished_at"]).timestamp()
    observation = result.get("input_observation_id")
    boundary = result.get("return_boundary") or {}
    if (started <= opened <= finished <= ended
            and result.get("action_id") == action.name
            and result.get("status") == "not_executed"
            and type(result.get("action_steps")) is int and result["action_steps"] == 0
            and result.get("command_outcome_unknown") is False
            and result.get("execution") is None and result.get("executions") == []
            and result.get("released") is False
            and boundary.get("triggered") is False and boundary.get("process_boundary") is False
            and observation and observation == result.get("final_observation_id")):
        return receipt
    return None


def cached_observation_id(info):
    from roboeden_runtime.observation import RobotSessionClient

    client = RobotSessionClient(Path(info["ipc_directory"]) / "bridge.sock", info["bridge_token"])
    try:
        return client.get_observation().extras["observation_id"]
    except (EOFError, KeyError, OSError, RuntimeError, ValueError):
        return None


def phase_clients_exited(*, include_detached=False):
    # The broker starts each trusted phase as the leader of its own process group.
    pid = os.getpid()
    if os.getpgrp() != pid:
        return False
    lease = os.environ.get("ROBOEDEN_GPU_PHASE")
    if include_detached and not lease:
        return False
    marker = os.fsencode(f"ROBOEDEN_GPU_PHASE={lease}")
    for process in Path("/proc").glob("[0-9]*/stat"):
        try:
            owner = int(process.parent.name)
            if owner == pid:
                continue
            state, _, group, *_ = process.read_text().rsplit(")", 1)[1].split()
            if state in {"Z", "X"}:
                continue
            if int(group) == pid:
                return False
            if include_detached and process.stat().st_uid == os.getuid():
                if marker in (process.parent / "environ").read_bytes().split(b"\0"):
                    return False
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            return False
    return True


def unchanged_host(info, before, log_directory, started):
    if not before:
        return False
    if any(path.stat().st_mtime >= started - 0.25 for path in log_directory.iterdir()):
        return False
    try:
        current = session()
    except RuntimeError:
        return False
    return (current["owner"] == info["owner"] and current["ipc_directory"] == info["ipc_directory"]
            and before == cached_observation_id(current))


def await_condition(predicate, seconds, message):
    limit = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= limit:
            raise TimeoutError(message)
        time.sleep(0.2)


def worker_specs():
    roots = (Path.home() / ".cache/roboeden/inference",
             Path(tempfile.gettempdir()) / f"roboeden-inference-{os.getuid()}")
    for root in roots:
        yield from root.glob("*/spec.json")


def resources(options):
    expected = dict(model="grasping", options=options, executable=sys.executable,
                    worker_module="roboeden_inference_runtime.worker")
    for path in worker_specs():
        if read(path) == expected:
            yield path.parent


def grasping_resource(info):
    from roboeden_runtime.configuration import load_runtime_configuration

    options = load_runtime_configuration(info["agent_config"]).grasping_options()
    items = list(resources(options))
    if len(items) != 1:
        raise RuntimeError("The active host must have exactly one matching grasping worker identity")
    return items[0], options


def connect_grasping(directory, options):
    from roboeden_inference_runtime.client import connect_or_start

    worker = connect_or_start("grasping", options=options, directory=directory, timeout_s=45)
    worker.close_client()


def running(pid):
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def park_grasping(directory):
    from roboeden_inference_runtime.client import RuntimeClient

    socket = directory / "worker.sock"
    if not socket.is_socket():
        return
    client = RuntimeClient(directory, timeout_s=15)
    try:
        pid = client.status()["pid"]
        client.stop()
    finally:
        client.close_client()
    await_condition(lambda: not socket.exists() and not running(pid), 20,
                    "The lane grasping worker has not exited")


def retire_zero_motion_worker(info, lease, opened):
    """Inside the original lane only; never signal a process or clear a broker gate."""
    from roboeden_inference_runtime.client import RuntimeClient

    directory, _ = grasping_resource(info)
    if not (directory / "worker.sock").is_socket():
        return True
    logs = Path(info["log_directory"]).resolve(strict=True)
    if not logs.is_relative_to(ROOT) or logs.name != "logs":
        raise ValueError("Not a lane-local controller log directory")
    with controller_idle(info):
        receipt = controller_no_motion([logs], opened, time.time())
        if not receipt or cached_observation_id(info) != read(receipt)["final_observation_id"]:
            return False
        client = RuntimeClient(directory, timeout_s=5)
        try:
            pid = client.status()["pid"]
            if type(pid) is not int or pid <= 1:
                raise ValueError("Invalid lane worker identity")
            proc = Path("/proc") / str(pid)
            if (proc.stat().st_uid != os.getuid()
                    or not (proc / "ns/pid").samefile("/proc/self/ns/pid")
                    or f"ROBOEDEN_GPU_PHASE={lease}".encode() not in (proc / "environ").read_bytes().split(b"\0")):
                raise ValueError("Worker does not belong to this interrupted lease")
            # Authenticate the worker through its private socket; stop inference,
            # not simulation. The trusted supervisor separately proves lease idle.
            client.stop()
        finally:
            client.close_client()
    return True


def await_late_no_motion(lease, opened, identity, seconds=240):
    """Bounded housekeeping after a quarantine, not a lease extension or a retry."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if (ROOT / "session.json").read_bytes() != identity:
                return
            if retire_zero_motion_worker(session(), lease, opened):
                return
        except (BlockingIOError, RuntimeError):
            pass  # A late terminal receipt may arrive after the client timeout.
        except (OSError, ValueError, TypeError, KeyError):
            return  # Identity/evidence not proven. Retain quarantine.
        time.sleep(2)


@contextmanager
def controller_idle(session):
    output = Path(session["control_output"]).resolve()
    if not (output == ROOT / "host/control"
            or output.parent.parent == ROOT and output.parent.name.startswith("host-resume-")):
        raise ValueError("Controller output does not belong to this host")
    with (output / ".controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("The lane controller is still running") from None
        yield


def session():
    from roboeden_runtime.hosting.session import read_session

    return read_session(Path("session.json"))


def start(args):
    output = args.output.resolve()
    replacements = []
    if args.resume_checkpoint or args.fresh_c0:
        if output.parent != ROOT or not output.name.startswith("host-resume-"):
            raise ValueError("Choose a fresh host-resume-* directory directly inside the run")
        if output.exists():
            raise ValueError("Choose an unused host output directory")
        replacements = ["--log-dir", ROOT / "host/control/logs"]
        if args.resume_checkpoint:
            checkpoint = args.resume_checkpoint.resolve()
            parent = checkpoint.parent
            host = parent.parent
            if (parent.name != "checkpoints" or host.parent != ROOT
                    or not (host.name == "host" or host.name.startswith("host-resume-"))
                    or not (checkpoint / "manifest.json").is_file()):
                raise ValueError("Use a retained original checkpoint from this lane")
            replacements.extend(["--resume-checkpoint", checkpoint])
        try:
            session()
        except RuntimeError:
            pass
        else:
            raise ValueError("The lane already has an active host")
        log_path = ROOT / f"{output.name}-host-console.log"
    else:
        if output != ROOT / "host" or Path("session.json").exists() or output.exists():
            raise ValueError("The lane already has a host record; inspect it before proceeding")
        log_path = ROOT / "host-console.log"
    with log_path.open("xb") as log:
        host = subprocess.Popen([*HOST, "--agent-config", os.environ["ROBOEDEN_RUN_CONFIG"],
                                 "--scene-package", os.environ["ROBOEDEN_SCENE_BUNDLE"],
                                 "--output", output, *replacements], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)

    def ready():
        if host.poll() is not None:
            raise RuntimeError(f"Official host exited before ready; inspect {log_path.name}")
        path = output / "host.json"
        return path.is_file() and read(path).get("status") == "ready" and Path("session.json").is_file()

    try:
        await_condition(ready, args.startup_timeout, "Official host readiness timed out; inspect host-console.log")
        metadata = read(output / "host.json")
        if args.fresh_c0 and (not metadata.get("initial_checkpoint") or metadata.get("checkpoint_restore")):
            raise RuntimeError("This host did not initialize a genuine C0")
        info = session()
        with controller_idle(info):
            directory, _ = grasping_resource(info)
            park_grasping(directory)
    except Exception as error:
        exited = host.poll() is not None
        if host.poll() is None:
            host.terminate()
            try:
                host.wait(timeout=15)
            except subprocess.TimeoutExpired:
                host.kill()
                host.wait()
        if exited and args.resume_checkpoint and (output / "host.json").is_file():
            failure = read(output / "host.json")
            if (failure.get("status") == "failed"
                    and failure.get("error") == "ValueError: checkpoint_resource_or_engine_mismatch"
                    and failure.get("applied_steps") == 0 and failure.get("video_frames") == 0
                    and not failure.get("checkpoint_restore") and not Path("session.json").exists()):
                print(f"Checkpoint import rejected before any action; see {log_path.name}", file=sys.stderr)
                return os.EX_UNAVAILABLE
        if (isinstance(error, TimeoutError) and str(error).startswith("Official host readiness timed out")
                and output.is_dir() and not Path("session.json").exists()
                and not list(output.glob("control/logs/*/result.json"))):
            receipt = dict(lease=os.environ["ROBOEDEN_GPU_PHASE"], cause="readiness_timeout",
                           host_exited=host.poll() is not None)
            (output / "startup-failure.json").write_text(json.dumps(receipt) + "\n")
        raise
    print("Official C0 host is ready; private grasping worker is parked.", flush=True)


def checkpoint_successor(info, logs, started):
    """Save the final physical successor, never replay or infer that its task goal holds."""
    if not info.get("checkpoint_socket"):
        return
    current = cached_observation_id(info)
    for path in logs.glob("*/result.json"):
        if path.stat().st_mtime < started:
            continue
        rec = read(path)
        action = path.parent.name
        if (not rec.get("started_at") or datetime.fromisoformat(rec["started_at"]).timestamp() < started
                or rec.get("action_id") != action or not current
                or rec.get("final_observation_id") != current or rec.get("status") != "completed"
                or rec.get("command_outcome_unknown") is not False or not rec.get("executions")):
            continue
        from roboeden_runtime.hosting.checkpoint import request_checkpoint
        saved = request_checkpoint(ROOT / "session.json", "save", "after-" + action)
        if saved["observation_id"] != current:
            raise ValueError("The checkpoint does not match the controller successor")
        print(f"Saved development successor {saved['checkpoint']} at {current}", flush=True)
        return


def command(args):
    argv = args.argv[1:] if args.argv and args.argv[0] == "--" else args.argv
    if not argv:
        raise ValueError("Supply a finite command after --")
    try:
        info = session()
    except RuntimeError as error:
        if str(error) not in NO_HOST:
            raise
        print(f"Stage 3 GPU phase rejected before controller startup: {error}", file=sys.stderr)
        return os.EX_UNAVAILABLE
    if args.planner_result and args.planner_result.exists():
        raise ValueError("Planner result must be a fresh path")
    with controller_idle(info):
        try:
            directory, options = grasping_resource(info)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Stage 3 GPU phase rejected before controller startup: {error}", file=sys.stderr)
            return os.EX_UNAVAILABLE
        if args.grasping:
            connect_grasping(directory, options)
        before = cached_observation_id(info) if not args.planner_result else None
    started = time.time()
    outcome = subprocess.run(argv, check=False)
    if args.planner_result:
        if not args.planner_result.is_file():
            code = outcome.returncode
            cause = f"signal={signal.Signals(-code).name}" if code < 0 else f"exit={code}"
            print(f"Independent planner stopped before its terminal result ({cause}); "
                  "preserve original receipts for supervisor recovery.", file=sys.stderr)
            # Preserve a signal-specific exit for the enclosing lease ledger. Never create a planner verdict.
            return 128 - code if code < 0 else 1
        result = read(args.planner_result)
        if (result.get("action_outcome_unknown") or result.get("status") not in
            {"awaiting_vlm_acceptance", "stopped", "completed"} or outcome.returncode not in {0, 1}):
            raise RuntimeError("Planner stopped with an unresolved execution outcome")
    with controller_idle(info):
        log_directory = Path(info["log_directory"]).resolve()
        if not log_directory.is_relative_to(ROOT) or not log_directory.is_dir():
            raise RuntimeError("The phase reported no trusted controller log directory")
        require_terminal_receipts(log_directory, started)
        if not args.planner_result and outcome.returncode:
            receipt = controller_no_motion([log_directory], started, time.time())
            if receipt is None:
                if (outcome.returncode > 0 and phase_clients_exited()
                        and unchanged_host(info, before, log_directory, started)):
                    park_grasping(directory)
                    if (phase_clients_exited(include_detached=True)
                            and unchanged_host(info, before, log_directory, started)):
                        print(f"Stage 3 client exited {outcome.returncode} with no controller activity. "
                              f"Verified unchanged host observation {before}.", file=sys.stderr)
                        return os.EX_UNAVAILABLE
                raise RuntimeError(f"Phase exited {outcome.returncode}; controller outcome must be checked")
            print(f"Client exited {outcome.returncode}; controller rejected the action with zero steps. "
                  f"Verified receipt: {receipt.relative_to(ROOT)}", flush=True)
        park_grasping(directory)
    # The host acquires its own controller lock while saving. Never hold ours
    # across the RPC, or spend a second motion to compensate for a save failure.
    if outcome.returncode == 0 and not args.planner_result:
        try:
            checkpoint_successor(info, log_directory, started)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            print(f"Development checkpoint unavailable: {error}. Inspect the checkpoint list "
                  "and original receipt; retry a save only, not the motion.", file=sys.stderr)


def stop(_):
    try:
        info = session()
    except RuntimeError as error:
        if str(error) not in NO_HOST:
            raise
        with ExitStack() as stack:
            for path in (ROOT / "session.lock", *ROOT.glob("host*/control/.controller.lock")):
                lock = stack.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any((path.parent / "worker.sock").is_socket() for path in worker_specs()):
                raise RuntimeError("An inference worker remains after the host exited")
            print("Stage 3 host already stopped; no active controller or inference socket.")
            return
    with controller_idle(info):
        directory, _ = grasping_resource(info)
        park_grasping(directory)
        subprocess.run([*HOST, "--stop"], check=True)
        await_condition(lambda: not running(info["owner"]["pid"]), 30,
                        "The official host did not exit")


def pending_restore(root):
    path = root / "supervisor-inbox/simulator-restore.json"
    if not path.is_file():
        return None
    plan = read(path)
    done = root / plan["output"] / "recovery-readback.json"
    if done.exists() and read(done).get("lease") == plan["lease"]:
        return None
    return plan


def check_restore_args(root, plan, args):
    from hashlib import sha256
    folder = root / plan["checkpoint"]
    if (args.phase != "start" or not args.resume_checkpoint
            or args.resume_checkpoint.resolve() != folder
            or args.output.resolve() != root / plan["output"]
            or sha256((folder / "manifest.json").read_bytes()).hexdigest() != plan["manifest_sha256"]):
        raise ValueError("Retired simulator: first import the exact verified checkpoint and output in supervisor-inbox/simulator-restore.json")


def verify_generation(root, plan, observation):
    folder = root / plan["output"]
    meta = read(folder / "host.json")
    imported = meta.get("checkpoint_restore") or {}
    if (meta.get("backend") != "simulation" or not observation
            or meta["owner"] == plan["old_host"] or imported.get("observation_id") != observation
            or imported.get("restored_from_state_id") != plan["state_id"]
            or observation.split(":")[0] == plan["source_observation"].split(":")[0]
            or observation.split(":")[-1] != plan["source_observation"].split(":")[-1]):
        raise RuntimeError("Replacement simulator checkpoint readback did not match; motion remains gated")
    path = folder / "recovery-readback.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(lease=plan["lease"], owner=meta["owner"],
                                   observation=observation, state_id=plan["state_id"])) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="phase", required=True)
    boot = stages.add_parser("start")
    boot.add_argument("--output", type=Path, default=Path("host"))
    source = boot.add_mutually_exclusive_group()
    source.add_argument("--resume-checkpoint", type=Path)
    source.add_argument("--startup-timeout", type=int, choices=range(1, 1801), metavar="SECONDS", default=180)
    source.add_argument("--fresh-c0", action="store_true", help="Start a genuine C0 in a fresh host-resume directory")
    stages.add_parser("stop")
    run = stages.add_parser("command")
    run.add_argument("--grasping", action="store_true", help="Bring the private grasping worker online for this phase")
    run.add_argument("--planner-result", type=Path)
    run.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if (os.environ.get("ROBOEDEN_STAGE") != "task_development" or not os.environ.get("ROBOEDEN_GPU_PHASE")
            or Path(os.environ.get("ROBOEDEN_AGENT_GENERATED", "/")).parent != ROOT):
            raise ValueError("Use the broker inside the officially launched Stage 3 run")
        plan = pending_restore(ROOT)
        if plan and args.phase != "stop":
            check_restore_args(ROOT, plan, args)
        result = {"start": start, "command": command, "stop": stop}[args.phase](args)
        if plan and args.phase == "start":
            verify_generation(ROOT, plan, cached_observation_id(session()))
        return result or 0
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        print(f"Stage 3 GPU phase failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
