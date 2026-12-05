"""Coordinate finite Stage 3 GPU phases across independent Stage 3 sandboxes."""

import argparse
from collections import deque
import hmac
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import uuid


BOUND = 4096
HOST = "127.0.0.1"


def send(stream, value):
    stream.write(json.dumps(value).encode() + b"\n")
    stream.flush()


def receive(stream):
    data = stream.readline(BOUND + 1)
    if not data:
        raise ConnectionError("GPU lease client or broker disconnected")
    if not data.endswith(b"\n") or len(data) > BOUND:
        raise ValueError("Expected one bounded GPU lease message")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("GPU lease message must be an object")
    return value


def active_tickets(status):
    """Read multi-seat state and historical single-seat snapshots."""
    return status.get("active", [status["current"]] if status.get("current") else [])


class Scheduler:
    def __init__(self, output, seats=1):
        self.output = output
        self.pending = deque()
        if seats < 1:
            raise ValueError("Expected at least one GPU seat")
        self.seats = seats
        self.active = {}
        self.blocked = set()
        self.condition = threading.Condition()

    @property
    def poisoned(self):
        return len(self.blocked) == self.seats

    def record(self, event, ticket=None, **fields):
        if ticket is not None:
            fields.update(lane=ticket["lane"], phase=ticket["phase"], lease=ticket["lease"])
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(time=time.time(), event=event, **fields)) + "\n")
        status = self.output / "status.json"
        pending = self.output / "status.json.tmp"
        owners = list(self.active.values())
        pending.write_text(json.dumps(dict(poisoned=self.poisoned, seats=self.seats,
                                           active=owners, blocked=sorted(self.blocked),
                                           current=owners[0] if self.seats == 1 and owners else None,
                                           queued=list(self.pending)), indent=2) + "\n")
        pending.replace(status)

    def model_gate(self, ticket):
        if (self.output / "restarting" / sha256(ticket["lane"].encode()).hexdigest()).is_file():
            raise RuntimeError("Seat is draining for same-assignment recovery")
        if (self.output.parent / "pause.request").exists():
            raise RuntimeError("Campaign paused; no new GPU work")
        if (ticket["phase"] != "host-stop" and
                (self.output / "model-holds" / sha256(ticket["lane"].encode()).hexdigest()).is_file()):
            raise RuntimeError("Reconstruction hold: inspect the supervisor notice; host-stop is permitted")

    def reserve(self, request, conn):
        ticket = dict(lane=request["lane"], phase=request["phase"], lease=uuid.uuid4().hex)
        with self.condition:
            if (self.output/"paused"/sha256(ticket["lane"].encode()).hexdigest()).is_file():
                raise RuntimeError("Task paused; no new GPU work")
            self.model_gate(ticket)
            if self.poisoned:
                raise RuntimeError("GPU queue is blocked pending verified idle recovery")
            if ticket["lane"] in self.blocked:
                raise RuntimeError("This GPU lane requires verified idle recovery")
            if ticket["lane"] in self.active or any(x["lane"] == ticket["lane"] for x in self.pending):
                raise RuntimeError("This lane already has a GPU request")
            self.pending.append(ticket)
            self.record("queued", ticket)
            waiting_since = time.monotonic()
            try:
                while len(self.active) >= self.seats or self.pending[0] != ticket:
                    self.condition.wait(.2)
                    self.model_gate(ticket)
                    if (self.output/"paused"/sha256(ticket["lane"].encode()).hexdigest()).is_file():
                        raise RuntimeError("Queued task was paused")
                    if self.poisoned:
                        raise RuntimeError("GPU queue is blocked pending verified idle recovery")
                    if select.select([conn], [], [], 0)[0]:
                        raise ConnectionError("GPU client disconnected or sent an unexpected queued message")
                if (self.output/"paused"/sha256(ticket["lane"].encode()).hexdigest()).is_file():
                    raise RuntimeError("Queued task was paused")
                self.model_gate(ticket)
                self.pending.popleft()
                self.active[ticket["lane"]] = ticket
                self.condition.notify_all()
                self.record("reserved", ticket, wait_seconds=time.monotonic() - waiting_since)
            finally:
                if ticket in self.pending:
                    self.pending.remove(ticket)
                    self.record("cancelled", ticket)
                    self.condition.notify_all()
        return ticket

    def started(self, ticket):
        with self.condition:
            self.record("started", ticket)

    def finish(self, ticket, *, safe, reason):
        with self.condition:
            assert self.active[ticket["lane"]] == ticket
            if safe:
                del self.active[ticket["lane"]]
            else:
                self.blocked.add(ticket["lane"])
            self.record("released" if safe else "blocked", ticket, reason=reason)
            self.condition.notify_all()


def recover_offline(scheduler, ticket, proof):
    # The lane remains owned during verification. Never hold the shared mutex during I/O.
    for _ in range(15):
        try:
            verified = proof.verified(ticket["lease"])
        except (OSError, ValueError, KeyError, TypeError):
            verified = False
        if verified:
            with scheduler.condition:
                if scheduler.active.get(ticket["lane"]) != ticket or ticket["lane"] not in scheduler.blocked:
                    return
                scheduler.blocked.remove(ticket["lane"])
                del scheduler.active[ticket["lane"]]
                scheduler.record("offline_idle_recovered", ticket, reason="Fresh zero-submission plan receipt, unchanged idle controller and no live lease process")
                scheduler.condition.notify_all()
            return
        time.sleep(2)


def idle_module():
    if __package__:
        from . import offline_idle
    else:
        import offline_idle
    return offline_idle


def registered_replay(directory, ticket, relative):
    if not isinstance(relative,str) or not re.fullmatch(r"planner-runs/[A-Za-z0-9_-]+",relative):
        raise ValueError("Invalid independent replay output")
    mapping=directory/"lanes"/sha256(ticket["lane"].encode()).hexdigest()
    run=Path(json.loads(mapping.read_text())["run"]).resolve(strict=True)
    folder=run/relative
    if folder.resolve()!=folder or (folder/"result.json").exists():
        raise ValueError("Replay must use a fresh independent output")
    entry=directory/"replays"/(ticket["lease"]+".json")
    entry.parent.mkdir(exist_ok=True)
    pending = entry.with_suffix(".pending")
    pending.write_text(json.dumps(dict(ticket=ticket, replay=relative, status="running", started_at=time.time())))
    os.link(pending, entry)
    pending.unlink()
    return entry,folder


def close_replay(registered,safe,reason):
    entry,folder=registered
    info=json.loads(entry.read_bytes())
    # This is host lifecycle evidence, never a planner verdict or authority to release an unknown lease.
    present=(folder/"result.json").is_file()
    info.update(status="ended" if safe and present else "interrupted", finished_at=time.time(),
                terminal_file_present=present,outcome_source="host",reason=reason)
    pending=entry.with_suffix(".pending")
    pending.write_text(json.dumps(info))
    pending.replace(entry)


class Request(socketserver.StreamRequestHandler):
    def handle(self):
        ticket = None
        proof = None
        replay = None
        phase_ledger = None
        running = False
        safe = True
        reason = "Client left before starting any process"
        scheduler = self.server.scheduler
        try:
            self.request.settimeout(5)
            payload = receive(self.rfile)
            lane = payload.get("lane")
            token = payload.get("token")
            expected = self.server.tokens.get(lane) if isinstance(lane, str) else None
            if expected is None or not isinstance(token, str) or not hmac.compare_digest(expected, token):
                raise ValueError("Invalid GPU lane credential")
            duration = payload.get("seconds")
            phase = payload.get("phase")
            if (type(duration) is not int or not 1 <= duration <= self.server.maximum
                    or not isinstance(phase, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", phase)):
                raise ValueError("Invalid GPU phase name or duration")
            ticket = scheduler.reserve(payload, self.request)
            mapping = scheduler.output / "lanes" / sha256(lane.encode()).hexdigest()
            if mapping.is_file():
                assigned=Path(json.loads(mapping.read_text())["run"])
                ledger=scheduler.output/"phases"/(ticket["lease"]+".json")
                ledger.parent.mkdir(exist_ok=True)
                logs=assigned/"host/control/logs"
                with ledger.open("x") as f:
                    json.dump(dict(ticket=ticket,started_at=time.time(),status="running",
                                   before=sorted(p.name for p in logs.glob("*/") if p.is_dir())),f)
                phase_ledger=ledger
            if "replay" in payload:
                replay = registered_replay(scheduler.output, ticket, payload["replay"])
            if isinstance(payload.get("offline_output"), str):
                try:
                    mapping = scheduler.output / "lanes" / sha256(lane.encode()).hexdigest()
                    run = Path(json.loads(mapping.read_text())["run"])
                    proof = idle_module().Proof(run, payload["offline_output"])
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # No proof: retain ordinary fail-closed semantics.
            send(self.wfile, {"status": "reserved", "lease": ticket["lease"]})
            if receive(self.rfile) != {"ack": ticket["lease"]}:
                raise ValueError("GPU reservation acknowledgement mismatch")
            # The client cannot start a process until it reads this second grant.
            if (scheduler.output/"paused"/sha256(lane.encode()).hexdigest()).is_file():
                raise RuntimeError("Task paused before GPU start")
            scheduler.model_gate(ticket)
            running = True
            safe = False
            reason = "Client lost while GPU work could still be running"
            scheduler.started(ticket)
            send(self.wfile, {"status": "start", "lease": ticket["lease"]})
            self.request.settimeout(duration + 10)
            result = receive(self.rfile)
            if result.get("lease") != ticket["lease"] or type(result.get("safe")) is not bool:
                raise ValueError("GPU release receipt mismatch")
            safe = result["safe"]
            reason = str(result.get("reason", "Command did not complete safely"))[:180]
            send(self.wfile, {"status": "released" if safe else "blocked"})
        except (OSError, ValueError, RuntimeError) as exc:
            if running:
                reason = str(exc) or reason
            try:
                send(self.wfile, {"status": "error", "reason": str(exc)})
            except OSError:
                pass
        finally:
            if ticket is not None:
                try:
                    if phase_ledger:
                        report=json.loads(phase_ledger.read_bytes())
                        report.update(status="ended" if safe else "interrupted",reason=reason,finished_at=time.time())
                        pending=phase_ledger.with_suffix(".pending");pending.write_text(json.dumps(report));pending.replace(phase_ledger)
                    if replay:
                        close_replay(replay, safe, reason)
                finally:
                    scheduler.finish(ticket, safe=safe, reason=reason)
                if not safe and proof is not None:
                    threading.Thread(target=recover_offline, args=(scheduler, ticket, proof), daemon=True).start()


class Broker(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def service_actions(self):
        # Only the trusted supervisor can write this directory. Compare-and-release one blocked ticket.
        sc = self.scheduler
        with sc.condition:
            for lane in tuple(sc.blocked):
                ticket = sc.active[lane]
                proof = sc.output / "reconciled" / (ticket["lease"] + ".json")
                if not proof.is_file():
                    continue
                try:
                    report = json.loads(proof.read_bytes())
                except (OSError, ValueError):
                    continue
                if report.get("ticket") != ticket or not report.get("receipts") or report.get("verdict") is not None:
                    continue
                sc.blocked.remove(lane)
                del sc.active[lane]
                sc.record("lane_idle_reconciled",ticket,proof=proof.name)
                sc.condition.notify_all()


def quarantine_orphans(scheduler, prior):
    """Restore occupied capacity, never treat loss of the broker as proof of idle."""
    tickets = active_tickets(prior)
    if len(tickets) > scheduler.seats or len({t["lane"] for t in tickets}) != len(tickets):
        raise ValueError("Cannot map prior GPU ownership to the configured seats")
    for ticket in tickets:
        lease = ticket["lease"]
        if not re.fullmatch(r"[0-9a-f]{32}", lease):
            raise ValueError("Invalid prior lease identity")
        scheduler.active[ticket["lane"]] = ticket
        scheduler.blocked.add(ticket["lane"])
        for kind in ("phases", "replays"):
            path = scheduler.output / kind / (lease + ".json")
            if not path.is_file():
                continue
            info = json.loads(path.read_bytes())
            if info["ticket"] != ticket:
                raise ValueError("Prior host receipt belongs to a different lease")
            if info["status"] == "running":
                info.update(status="interrupted", reason="GPU broker disconnected; physical status unconfirmed",
                            finished_at=time.time(), outcome_source="host")
                pending = path.with_suffix(".pending")
                pending.write_text(json.dumps(info))
                pending.replace(path)


def serve(args):
    directory = args.state_dir
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / "status.json"
    prior = json.loads(status.read_bytes()) if status.exists() else {}
    if active_tickets(prior) and not (args.verified_idle or args.quarantine_orphans):
        raise SystemExit("Prior GPU owner unresolved. Confirm it is idle before restarting with --verified-idle.")
    tokens = json.loads(args.tokens.read_text())
    if not isinstance(tokens, dict) or not tokens or any(
        not isinstance(k, str) or not isinstance(v, str) or len(v) < 32 for k, v in tokens.items()
    ):
        raise SystemExit("Invalid GPU credential inventory")
    with Broker((HOST, args.port), Request) as broker:
        broker.tokens, broker.maximum = tokens, args.maximum
        broker.scheduler = Scheduler(directory, args.seats)
        if args.quarantine_orphans:
            quarantine_orphans(broker.scheduler, prior)
        broker.scheduler.record("broker_ready", port=broker.server_address[1])
        (directory / "ready.json").write_text(json.dumps({"host": HOST, "port": broker.server_address[1]}) + "\n")
        broker.serve_forever()


def stop_group(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def phase_rejected_before_action(command, status):
    """Recognize a pre-action rejection from the official phase wrapper."""
    return (status == os.EX_UNAVAILABLE and len(command) >= 4
            and Path(command[0]).name.startswith("python") and command[1] == "-B"
            and Path(command[2]).resolve() == Path.cwd() / "dispatch/stage_phase.py"
            and command[3] in {"command", "start"})


def wait_phase(process, seconds, watched):
    deadline = time.monotonic() + seconds
    while True:
        status = process.poll()
        if status is not None:
            return status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, seconds)
        received = signal.sigtimedwait(watched, min(remaining, 0.15))
        if received:
            # The kernel can hide a sender that is outside the stage PID namespace.
            raise InterruptedError(f"signal={signal.Signals(received.si_signo).name} "
                                   f"sender_pid={received.si_pid or 'unavailable'} sender_uid={received.si_uid}")


def run(args):
    settings = json.loads(args.config.read_text())
    if settings["host"] != HOST:
        raise SystemExit("GPU lease broker must stay on loopback")
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        raise SystemExit("Give one finite command after --")
    with socket.create_connection((HOST, settings["port"]), timeout=5) as conn:
        with conn.makefile("rwb") as stream:
            request = dict(lane=settings["lane"], token=settings["token"], phase=args.phase, seconds=args.seconds)
            if (Path(__file__).parent / "offline_idle.py").is_file():
                offline = idle_module().output_argument(command)
                if offline:
                    request["offline_output"] = offline
            if "--whole-task-benchmark" in command:
                if command.count("--planner-result") != 1:
                    raise ValueError("Independent L5 requires --planner-result planner-runs/<id>/result.json")
                result=Path(command[command.index("--planner-result")+1])
                if result.is_absolute():
                    result = result.relative_to(Path.cwd())
                if result.name!="result.json":
                    raise ValueError("Expected a run-relative independent planner result")
                request["replay"]=result.parent.as_posix()
            send(stream, request)
            conn.settimeout(args.wait)
            reply = receive(stream)
            if reply["status"] != "reserved":
                raise SystemExit(reply.get("reason", "GPU phase was not reserved"))
            lease = reply["lease"]
            conn.settimeout(5)
            send(stream, {"ack": lease})
            if receive(stream) != {"status": "start", "lease": lease}:
                raise SystemExit("GPU start was not granted")
            watched = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
            original = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
            process = None
            opened = time.time()
            identity = None
            # Only the official supervised development wrapper can own the private
            # grasping worker. Never clean up an L5 replay or a free-form command.
            if (len(command) >= 6 and Path(command[0]).name in {"python", "python3"}
                    and command[1] == "-B" and Path(command[2]).resolve() == Path.cwd() / "dispatch/stage_phase.py"
                    and command[3:6] == ["command", "--grasping", "--"]
                    and os.environ.get("ROBOEDEN_STAGE") == "task_development"):
                try:
                    identity = Path("session.json").read_bytes()
                except OSError:
                    pass
            try:
                try:
                    process = subprocess.Popen(command, start_new_session=True,
                        preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_SETMASK, original),
                        env={**os.environ, "ROBOEDEN_GPU_PHASE": lease})
                    status = wait_phase(process, args.seconds, watched)
                    rejected = phase_rejected_before_action(command, status)
                    safe = status == 0 or rejected
                    reason = ("Official phase rejected the operation before any action"
                              if rejected else f"Command exited with status {status}")
                except (OSError, subprocess.TimeoutExpired, InterruptedError) as exc:
                    print(f"GPU lease {lease}: {exc}", file=sys.stderr, flush=True)
                    if process is not None:
                        stop_group(process)
                    detail = f"lease timeout after {args.seconds}s" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
                    status, safe, reason = 1, False, f"Command interrupted or incomplete: {detail}"
                send(stream, {"lease": lease, "safe": safe, "reason": reason})
                receive(stream)
            finally:
                # A pending termination must not preempt the release receipt.
                signal.pthread_sigmask(signal.SIG_SETMASK, original)
            if not safe and identity is not None:
                if __package__:
                    from .stage_phase import await_late_no_motion
                else:
                    from stage_phase import await_late_no_motion
                await_late_no_motion(lease, opened, identity)
            return status if status >= 0 else 128 - status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    server = roles.add_parser("serve")
    server.add_argument("--tokens", type=Path, required=True)
    server.add_argument("--state-dir", type=Path, required=True)
    server.add_argument("--port", type=int, default=0)
    server.add_argument("--seats", type=int, default=1)
    server.add_argument("--maximum", type=int, default=2400)
    recovery = server.add_mutually_exclusive_group()
    recovery.add_argument("--verified-idle", action="store_true")
    recovery.add_argument("--quarantine-orphans", action="store_true")
    client = roles.add_parser("run")
    client.add_argument("--config", type=Path, default=Path("gpu_lease.json"))
    client.add_argument("--phase", required=True)
    client.add_argument("--seconds", type=int, required=True)
    client.add_argument("--wait", type=int, default=3600)
    client.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        return serve(args) if args.role == "serve" else run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"GPU lease failure: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
