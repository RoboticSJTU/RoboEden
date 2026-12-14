"""Serve a Stage 3 campaign dashboard and collect optional human feedback."""

import argparse
from base64 import b64decode
from datetime import datetime
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import re
from secrets import token_urlsafe
from threading import Lock
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from roboeden.stages.task_imagination.proposal.task_text import instruction
from roboeden.stages.skill_learning.feedback.acceptance import slot_plan, whole_task_acceptance
from roboeden.stages.skill_learning.feedback.feasibility import record_reply
from .usage import planner_tokens, reported_development_tokens, task_usage


TEMPLATE = Path(__file__).with_name("templates") / "live_progress.html"
ARCHIVE_NAME = re.compile(r"\d{8}-\d{6}\.html")
HINT_ID = re.compile(r"[0-9a-f]{64}")
HINT_EVIDENCE = re.compile(r"/human-hints/([0-9a-f]{64})/(evidence|attachment)/(\d+)")
HINT_REPLY = re.compile(r"/human-hints/([0-9a-f]{64})/reply")
EVIDENCE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
                  ".json": "application/json", ".md": "text/plain; charset=utf-8"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_REPLY_BYTES = ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 65536


def read_record(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def process_inventory(bootstrap):
    running, writers = set(), set()
    for process in Path("/proc").glob("[0-9]*"):
        try:
            fields = (process / "stat").read_text().rsplit(") ", 1)[1].split()
            if fields[0] in {"Z", "T", "t"}:
                continue
            identity = next((line.split()[-1] for line in (process / "status").read_text().splitlines()
                             if line.startswith("NSpid:")), process.name)
            running.add((identity, fields[19]))
            log = (process / "fd/1").readlink()
            if log.parent == bootstrap and log.suffix == ".jsonl":
                writers.add(log)
        except (OSError, IndexError):
            continue
    return running, writers


def summarize_lane(run, plan, task_label, registered, bootstrap, categories, *, completed=False):
    receipts = sum(
        read_record(path).get("action_steps", 0) > 0
        for path in (run / "host/control/logs").glob("*/result.json")
    )
    attempts, accepted, seen = [], set(), set()
    published = sorted((run / "edge-attempts").glob("*.json"))
    scoped = sorted([*run.glob("route-trials/*/attempt-*/attempt.json"), *run.glob("c0-route/*/*/attempt.json")])
    replay = {}
    if scoped or completed:
        try:
            proof = whole_task_acceptance(run, plan)
            if proof:
                replay = read_record(run / proof)
        except (KeyError, OSError, TypeError, ValueError):
            pass
    for path in [*published, *scoped]:
        try:
            contents = path.read_bytes()
            info = json.loads(contents)
            recorded = path.stat().st_mtime
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        edge = info.get("edge_id") or info.get("operator_id")
        attempt_id = info.get("attempt_id") or path.stem
        if not edge or not info.get("status") or attempt_id in seen:
            continue
        seen.add(attempt_id)
        status = info["status"]
        if status == "accepted":
            if registered.get(f"{run.name}/{path.name}") == sha256(contents).hexdigest():
                accepted.add(edge)
            elif str(path.relative_to(run)) in replay.get("attempts", []) and edge in replay.get("route", []):
                accepted.add(edge)
            else:
                status = "acceptance_pending"
        attempts.append(dict(recorded=recorded, task=task_label, edge=edge, context=info.get("context"),
                             status=status, action_receipt=bool(info.get("action_receipt")),
                             elapsed=info.get("elapsed_seconds"), tokens=planner_tokens(info),
                             development_tokens=reported_development_tokens(info),
                             outcome=info.get("observed_outcome", "")))
    latest = max(attempts, key=lambda attempt: attempt["recorded"], default={})
    edges = [edge["edge_id"] for edge in plan.get("edges", [])]
    replay_edges = [step if isinstance(step, str) else
                    (step.get("operator") or step.get("edge_id")) if isinstance(step, dict) else None
                    for step in replay.get("route", ())]
    if replay_edges and all(isinstance(edge, str) and edge for edge in replay_edges):
        selected = set(replay_edges)
        route_accepted = len(selected)
    else:
        selected = set(edges)
        route_accepted = len(accepted & selected)
    usage = task_usage(run, bootstrap, edges, attempts, accepted, categories)
    return dict(accepted=route_accepted, total=len(selected), actions=receipts,
                attempts=len(attempts), latest_edge=latest.get("edge"), usage=usage), attempts


def bootstrap_finished(path):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 32768))
            lines = stream.read().splitlines()
    except OSError:
        return False
    for line in reversed(lines):
        try:
            event = json.loads(line).get("type")
        except (AttributeError, UnicodeError, ValueError):
            continue
        if event == "turn.started":
            return False
        if event in {"turn.completed", "turn.failed"}:
            return True
    return False


def slot_status(slot, *, worker, host, lease, queued, gpu_blocked, accepted, dispatch_mode, now,
                run_is_assigned):
    seat = slot["seat"]
    if slot["phase"] == "vacant":
        if accepted or slot.get("outcome") == "accepted":
            return "vacant_accepted", None
        return ("vacant_blocked" if slot.get("outcome") == "blocked" else "vacant"), None
    if seat == lease.get("lane"):
        return ("gpu_blocked" if gpu_blocked else "executing"), lease.get("phase")
    if seat in queued:
        return "queued", queued[seat]
    if worker:
        return "worker", None
    if host:
        return "host_only", None
    if accepted:
        return "accepted", None
    if run_is_assigned:
        try:
            if whole_task_acceptance(Path(slot["run"]), slot_plan(slot)):
                return "replay_pending_registration", None
        except (KeyError, OSError, TypeError, ValueError):
            pass
    if dispatch_mode == "stale":
        return "dispatch_stale_no_process", None
    if bootstrap_finished(Path(slot["log"])):
        return "worker_exited", None
    if dispatch_mode != "paused_by_request" and now.timestamp() < slot.get("deadline", 0):
        return "launch_pending", None
    return "no_process", None


def campaign_hint(board, runs, assignments, key):
    if not HINT_ID.fullmatch(key):
        return None
    request = read_record(board / "human-hints" / f"{key}.request.json")
    if request.get("id") != key or not request.get("task") or not request.get("run"):
        return None
    run = Path(request["run"]).resolve()
    if run.parent != runs or not any(
        job["task"] == request["task"] and (board / job["run"]).resolve() == run
        for job in assignments.get("assigned", ())
    ):
        return None
    return request


def decode_feedback_image(data):
    from PIL import Image

    content = b64decode(data, validate=True)
    if not content or len(content) > MAX_IMAGE_BYTES:
        raise ValueError("Invalid feedback image size")
    formats = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
    try:
        with Image.open(BytesIO(content), formats=tuple(formats)) as image:
            if image.width * image.height > 16_000_000 or getattr(image, "is_animated", False):
                raise ValueError("Unsupported feedback image dimensions")
            suffix = formats[image.format]
            image.verify()
    except (Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise ValueError("Invalid feedback image") from error
    return suffix, content


def collect_hints(board, runs, assignments, labels):
    folder = board / "human-hints"
    latest = {}
    accepted = set(assignments.get("accepted_tasks", ()))
    for path in folder.glob("*.request.json"):
        key = path.name.removesuffix(".request.json")
        request = campaign_hint(board, runs, assignments, key)
        if request is None:
            continue
        task = request["task"]
        stamp = request.get("published_ns", 0)
        if stamp <= latest.get(task, {}).get("published_ns", -1):
            continue
        reply = read_record(folder / f"{key}.reply.json")
        latest[task] = dict(id=key, task=task, title=labels.get(task, request.get("title") or task),
                            question=request.get("question", ""), blocker=request.get("observed_blocker", ""),
                            published_ns=stamp, decision=reply.get("decision"), feedback=reply.get("feedback"),
                            closed=task in accepted and not reply,
                            attachments=[f"/human-hints/{key}/attachment/{index}"
                                         for index, _ in enumerate(reply.get("attachments", ()))],
                            evidence=[dict(name=Path(item.get("source", item["path"])).name,
                                           url=f"/human-hints/{key}/evidence/{index}")
                                      for index, item in enumerate(request.get("evidence", ()))
                                      if Path(item["path"]).suffix.lower() in EVIDENCE_TYPES])
    return sorted(latest.values(), key=lambda hint: hint["published_ns"], reverse=True)


def collect(board, runs, run_prefix, titles, now):
    assignment = read_record(board / "assignments.json")
    dispatch = read_record(board / "dispatch-status.json")
    config = read_record(board / "dispatch-config.json")
    gpu_file = Path(config.get("broker_status", board / "gpu/status.json"))
    if not gpu_file.is_absolute():
        gpu_file = runs.parents[1] / gpu_file
    gpu_file = gpu_file.resolve()
    allowed = gpu_file.is_relative_to(board) or gpu_file.is_relative_to(runs.parent / "task_design")
    gpu = read_record(gpu_file) if allowed else {}
    registered = read_record(board / "review-status.json").get("processed", {})
    classes = read_record(board / "ranking.json").get("action_classes") or read_record(board / "action-classes.json")
    categories = {str(item["edge_id"]).removeprefix("E"): item["category"]
                  for item in classes if item.get("category")}
    lease = gpu.get("current") or {}
    queued = {job["lane"]: job["phase"] for job in gpu.get("queued", [])}
    paused = (board / "pause-continuous-dispatch.request").is_file()
    mode = dispatch.get("mode", "")
    updated = dispatch.get("updated_at")
    if paused:
        mode = "paused_by_request"
    elif updated and (now - datetime.fromisoformat(updated)).total_seconds() > 30:
        mode = "stale"

    running, writers = process_inventory(board / "bootstrap")
    tasks, attempts, hosts, slots = [], [], set(), []
    labels, summaries, assigned_runs = {}, {}, set()
    accepted_tasks = set(assignment.get("accepted_tasks", []))
    active_tasks = set(assignment.get("active_tasks", []))
    blocked_tasks = set(assignment.get("blocked_tasks", []))
    live_slots = {slot["run"]: slot for slot in dispatch.get("slots", ()) if slot["phase"] != "vacant"}
    for job in assignment.get("assigned", []):
        run = (board / job["run"]).resolve()
        if run.parent != runs or not run.name.startswith(run_prefix + "-"):
            continue
        assigned_runs.add(run)
        task = job["task"]
        plan = read_record(run / "edge-plan.json")
        if slot := live_slots.get(str(run)):
            try:
                plan = slot_plan(slot)
            except (KeyError, OSError, TypeError, ValueError):
                pass
        label = f"{plan.get('terminal', '')} {titles.get(task, task)}".strip()
        labels[task] = label
        for path in run.glob("host*/host.json"):
            info = read_record(path)
            owner = info.get("owner", {})
            if info.get("status") in {"ready", "starting"} and (
                    str(owner.get("pid")), str(owner.get("start_ticks"))) in running:
                hosts.add(run)
                break
        summary, records = summarize_lane(run, plan, label, registered, board / "bootstrap", categories,
                                          completed=task in accepted_tasks)
        summary["latest_edge"] = summary["latest_edge"] or job.get("start")
        summaries[task] = summary
        attempts.extend(records)

    by_task = {}
    for slot in dispatch.get("slots", []):
        seat, task = slot["seat"], slot["task"]
        run = Path(slot["run"]) if slot["run"] else None
        host = run in hosts
        status, phase = slot_status(
            slot, worker=bool(slot["log"] and Path(slot["log"]) in writers), host=host, lease=lease, queued=queued,
            gpu_blocked=gpu.get("poisoned"), accepted=task in accepted_tasks, dispatch_mode=mode,
            now=now, run_is_assigned=run in assigned_runs,
        )
        if slot["phase"] != "vacant":
            by_task[task] = status
        slots.append(dict(seat=seat, task=labels.get(task, titles.get(task, task)),
                          status=status, phase=phase, host=host))

    hints = collect_hints(board, runs, assignment, labels)
    by_hint = {hint["task"]: hint for hint in hints}
    for task, summary in summaries.items():
        if task in accepted_tasks:
            status = "accepted"
        elif task in by_task:
            status = by_task[task]
        elif task in blocked_tasks:
            status = "blocked"
        elif task in active_tasks:
            status = "no_seat"
        else:
            status = "assigned"
        hint = by_hint.get(task)
        feedback = None
        if hint and not hint["closed"]:
            feedback = hint["decision"] or "pending"
        tasks.append(dict(id=task, task=labels[task], status=status, feedback=feedback, **summary))

    return dict(checked_at=now.strftime("%Y-%m-%d %H:%M:%S"), mode=mode, slots=slots, tasks=tasks,
                gpu_blocked=bool(gpu.get("poisoned")), gpu_phase=lease.get("phase"), queue=len(queued),
                cases=sum(1 for _ in (board / "experience_registry/cases").glob("*.json")),
                actions=sum(task["actions"] for task in tasks),
                attempts=sorted(attempts, key=lambda item: item["recorded"], reverse=True)[:24],
                hints=hints)


class ProgressHandler(BaseHTTPRequestHandler):
    def send_content(self, content, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-RoboEden-Campaign", self.server.board.name)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def send_result(self, status, code):
        self.send_content(json.dumps({"status": code}).encode(), "application/json", status)

    def evidence(self, key, kind, index):
        assignments = read_record(self.server.board / "assignments.json")
        request = campaign_hint(self.server.board, self.server.runs, assignments, key)
        if not request:
            return self.send_error(404)
        try:
            run = Path(request["run"]).resolve()
            if kind == "attachment":
                reply = read_record(self.server.board / "human-hints" / f"{key}.reply.json")
                item = reply["attachments"][index]
                root = (run / "feasibility-feedback/human-replies" / key).resolve()
            else:
                item = request["evidence"][index]
                root = (run / "feasibility-feedback/evidence" / key).resolve()
            file = (run / item["path"]).resolve(strict=True)
            content_type = EVIDENCE_TYPES.get(file.suffix.lower())
            if not content_type or not file.is_relative_to(root) or not root.is_relative_to(run):
                return self.send_error(404)
            content = file.read_bytes()
            if sha256(content).hexdigest() != item["sha256"]:
                return self.send_error(404)
        except (IndexError, KeyError, OSError, ValueError):
            return self.send_error(404)
        return self.send_content(content, content_type)

    def do_GET(self):
        route = urlsplit(self.path).path
        leaf = route.removeprefix("/archive/")
        try:
            if route in {"/", "/index.html"}:
                content = self.server.render()
            elif route.startswith("/archive/") and ARCHIVE_NAME.fullmatch(leaf):
                content = (self.server.archive / leaf).read_bytes()
            elif match := HINT_EVIDENCE.fullmatch(route):
                return self.evidence(match[1], match[2], int(match[3]))
            else:
                self.send_error(404)
                return
        except FileNotFoundError:
            self.send_error(404)
            return
        self.send_content(content, "text/html; charset=utf-8")

    def do_POST(self):
        match = HINT_REPLY.fullmatch(urlsplit(self.path).path)
        if not match or self.server.feedback_token is None:
            return self.send_result(404, "not_found")
        supplied_token = self.headers.get("X-RoboEden-Feedback", "").encode()
        if (self.headers.get("Origin") != self.server.feedback_origin
                or not compare_digest(supplied_token, self.server.feedback_token.encode())):
            return self.send_result(403, "forbidden")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REPLY_BYTES or self.headers.get_content_type() != "application/json":
                raise ValueError("Invalid human feedback payload")
            data = json.loads(self.rfile.read(size))
            decision, feedback = data["decision"], data["feedback"]
            if decision not in {"hint", "infeasible"} or not isinstance(feedback, str):
                raise ValueError("Invalid feedback or decision")
            image = decode_feedback_image(data["image"]) if data.get("image") else None
            if not feedback.strip() and not (decision == "hint" and image):
                raise ValueError("Missing feedback or decision")
        except (KeyError, TypeError, UnicodeError, ValueError):
            return self.send_result(400, "invalid_reply")
        with self.server.reply_lock:
            assignments = read_record(self.server.board / "assignments.json")
            request = campaign_hint(self.server.board, self.server.runs, assignments, match[1])
            if not request:
                return self.send_result(404, "not_found")
            if request["task"] in assignments.get("accepted_tasks", ()):
                return self.send_result(409, "task_closed")
            try:
                record_reply(self.server.board, match[1], decision, feedback, image=image)
            except (KeyError, TypeError, ValueError):
                return self.send_result(409, "conflict")
            except OSError:
                return self.send_result(500, "write_failed")
        return self.send_result(200, "recorded")

    def log_message(self, *_):
        pass


class ProgressServer(ThreadingHTTPServer):
    def __init__(self, config):
        self.board, self.runs = config.board.resolve(strict=True), config.runs.resolve(strict=True)
        self.zone = ZoneInfo(config.timezone)
        self.scene_id = read_record(self.board / "campaign.json")["scene_id"]
        self.run_prefix = read_record(self.board / "dispatch-config.json")["run_prefix"]
        self.titles = {task["name"]: instruction(task, language="zh") or instruction(task)
                       for scene in (read_record(config.catalog) if config.catalog else [])
                       if scene["scene_id"] == self.scene_id for task in scene["tasks"]}
        self.archive = config.output.resolve() / "archive"
        self.archive.mkdir(parents=True, exist_ok=True)
        self.template = TEMPLATE.read_text(encoding="utf-8")
        self.bucket = None
        super().__init__((config.bind, config.port), ProgressHandler)
        self.feedback_token = token_urlsafe(32) if config.enable_human_feedback else None
        self.feedback_origin = f"http://{config.bind}:{self.server_address[1]}"
        self.reply_lock = Lock()

    def render(self, now=None, *, snapshot=False):
        now = now or datetime.now(self.zone)
        data = collect(self.board, self.runs, self.run_prefix, self.titles, now)
        data.update(scene=self.scene_id.upper(), snapshot=snapshot, timezone=str(self.zone),
                    feedback_token=None if snapshot else self.feedback_token,
                    archives=[path.name for path in sorted(self.archive.glob("*.html"), reverse=True)
                              if ARCHIVE_NAME.fullmatch(path.name)][:48])
        for attempt in data["attempts"]:
            attempt["time"] = datetime.fromtimestamp(attempt["recorded"], self.zone).strftime("%H:%M:%S")
        payload = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
        return self.template.replace("{{progress_data}}", payload).encode("utf-8")

    def service_actions(self):
        now = datetime.now(self.zone)
        bucket = now.replace(minute=now.minute // 30 * 30, second=0, microsecond=0)
        if self.bucket == bucket:
            return
        destination = self.archive / f"{now:%Y%m%d-%H%M%S}.html"
        temporary = destination.with_suffix(".tmp")
        try:
            temporary.write_bytes(self.render(now, snapshot=True))
            temporary.replace(destination)
        except (OSError, ValueError) as error:
            print(f"Snapshot retry needed: {type(error).__name__}", flush=True)
        else:
            self.bucket = bucket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=Path, required=True, help="Campaign directory under runs/task_design")
    parser.add_argument("--runs", type=Path, required=True, help="Stage 3 directory containing run assignments")
    parser.add_argument("--catalog", type=Path, help="Task design tasks.json for localized task descriptions")
    parser.add_argument("--output", type=Path, required=True, help="Local directory for timestamped snapshots")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--enable-human-feedback", action="store_true",
                        help="Accept replies to existing human hint requests from this dashboard")
    with ProgressServer(parser.parse_args()) as server:
        server.service_actions()
        server.serve_forever(poll_interval=5)


if __name__ == "__main__":
    main()
