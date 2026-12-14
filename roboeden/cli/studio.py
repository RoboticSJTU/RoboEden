"""Loopback-only control plane; only explicitly selected public evidence is served."""

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import mimetypes
from pathlib import Path
import re
import secrets
import subprocess
import sys
from urllib.parse import urlsplit
from .core import (
    ROOT,
    SCENES,
    PHASE_LABELS,
    PHASES,
    atomic,
    env,
    identifier,
    settings,
    settings_file,
    validate,
)
from . import planner_feed

JOBS = ROOT / "runs/studio"


def obj(path, default=None):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return default


def evidence(id):
    identifier(id)
    w = ROOT / "runs"
    base = w / "evaluation" / id
    design = w / "task_design" / (id + "-design")
    proposal = design.with_name(id + "-tasks")
    cap = w / "capture" / id / "recording"
    bundle = w / "reconstruction" / id / "agent_bundle"
    return {
        "live.jpg": base / "host/evidence/live.jpg",
        "episode.mp4": base / "host/evidence/recording.mp4",
        "wrist.png": base / "task/initial/camera-wrist.png",
        "external.png": base / "task/initial/camera-external.png",
        "capture.jpg": cap / "initial_objects.jpg",
        "capture.mp4": cap / "scene_rgb.mp4",
        "initial.png": proposal
        / "observations"
        / obj(JOBS / id / "status.json", {}).get("scene", "unknown")
        / "agentview.png",
        "recording.json": cap / "result.json",
        "scene.json": bundle / "scene.json",
        "tasks.json": proposal / "tasks.json",
        "full-graph.json": design / "state_graphs.json",
        "minimum.json": design / "minimum.json",
    }


@lru_cache(maxsize=12)
def host_receipts(path, revision):
    # Key on the host report revision, not the polling rate. Never send full transcripts.
    report = obj(path, {})
    return [
        {key: row[key] for key in ("index", "tool", "status", "reason") if key in row}
        for row in report.get("action_ledger", [])
    ]


def summary(id):
    identifier(id)
    job = JOBS / id
    s = obj(job / "status.json") or obj(job / "request.json")
    if not s:
        raise FileNotFoundError("Unknown job")
    detail = {
        k: s[k]
        for k in (
            "id",
            "scene",
            "method",
            "status",
            "task",
            "phase",
            "planner_result",
            "reason",
            "completed",
        )
        if k in s
    }
    detail["artifacts"] = [k for k, v in evidence(id).items() if v.is_file()]
    if s["method"] == "offline":
        design = ROOT / "runs/task_design" / (id + "-design")
        tasks = obj(design.with_name(id + "-tasks") / "tasks.json", [])
        detail["tasks"] = [t["instruction"] for row in tasks for t in row["tasks"]]
        tree = obj(design / "minimum.json")
        detail["tree"] = tree
        supervisor = design.with_name(id + "-supervisor")
        live = obj(supervisor / "public/live.json", {})
        detail["jobs"] = live.get("jobs", [])
        detail["edges"] = live.get("scene", {}).get("working_edges", [])
        dash = obj(supervisor / "dashboard.json", {})
        if dash.get("bind") == "127.0.0.1":
            detail["supervisor"] = f"http://127.0.0.1:{int(dash['port'])}/"
    else:
        base = ROOT / "runs/evaluation" / id
        detail["planner"] = planner_feed.projection(base / "task")
        report = base / "report.json"
        if report.is_file():
            detail["actions"] = host_receipts(report, report.stat().st_mtime_ns)
        detail["phase"] = obj(base / "host/host.json", {}).get(
            "status", s.get("status")
        )
        detail["result"] = obj(base / "task/result.json", {}).get("reason")
    return detail


def serve(port):
    jobs = {}
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, data, mime="application/json"):
            if mime == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def valid_host(self):
            return self.headers.get("Host") in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            )

        def do_GET(self):
            if not self.valid_host():
                return self.send(403, {"error": "Local host required"})
            path = urlsplit(self.path).path
            try:
                if path in (
                    "/",
                    "/offline",
                    "/planning",
                    "/app.js",
                    "/monitor.js",
                    "/style.css",
                ):
                    file = ROOT / "roboeden/studio" / (path[1:] if "." in path else "index.html")
                    return self.send(
                        200,
                        file.read_bytes(),
                        mimetypes.guess_type(file)[0] + "; charset=utf-8",
                    )
                if path == "/api/session":
                    ids = [
                        p.name
                        for p in JOBS.glob("*")
                        if p.is_dir()
                        and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,55}", p.name)
                    ]
                    ids.sort(key=lambda s: (JOBS / s).stat().st_mtime, reverse=True)
                    return self.send(
                        200,
                        dict(
                            token=token,
                            scenes=SCENES,
                            phases=PHASE_LABELS,
                            settings=settings(),
                            runs=ids[:100],
                        ),
                    )
                if match := re.fullmatch(r"/api/jobs/([\w-]+)", path):
                    return self.send(200, summary(match[1]))
                if match := re.fullmatch(
                    r"/planner-media/([a-z0-9_-]+)/([A-Za-z0-9_.-]+)", path
                ):
                    task = ROOT / "runs/evaluation" / identifier(match[1]) / "task"
                    data, mime = planner_feed.media_content(task, match[2])
                    return self.send(200, data, mime)
                if match := re.fullmatch(r"/artifacts/([\w-]+)/([a-z.-]+)", path):
                    p = evidence(match[1])[match[2]]
                    if not p.resolve().is_relative_to(ROOT / "runs") or not p.is_file():
                        raise FileNotFoundError
                    # Stream large capture files instead of reading them into memory.
                    tag = f'"{p.stat().st_mtime_ns:x}"'
                    if self.headers.get("If-None-Match") == tag:
                        self.send_response(304)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("ETag", tag)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header(
                        "Content-Type",
                        mimetypes.guess_type(p)[0] or "application/octet-stream",
                    )
                    self.send_header("Content-Length", str(p.stat().st_size))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    import shutil

                    with p.open("rb") as f:
                        shutil.copyfileobj(f, self.wfile)
                    return
                self.send(404, {"error": "Not found"})
            except (KeyError, OSError, ValueError):
                self.send(404, {"error": "No published evidence"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (
                not self.valid_host()
                or origin != f"http://{self.headers.get('Host')}"
                or not secrets.compare_digest(
                    token, self.headers.get("X-Studio-Token", "")
                )
            ):
                return self.send(403, {"error": "Invalid local session"})
            try:
                n = int(self.headers["Content-Length"])
                if not 0 < n < 16384:
                    raise ValueError("Invalid request size")
                d = json.loads(self.rfile.read(n))
                if self.path == "/api/settings":
                    atomic(settings_file(), validate(d))
                    return self.send(200, {"saved": True})
                id = identifier(d["id"])
                job = JOBS / id
                if self.path == "/api/stop":
                    if not job.exists():
                        raise ValueError("Unknown run")
                    (job / "stop.request").touch()
                    return self.send(202, {"requested": True})
                if self.path != "/api/start":
                    raise ValueError("Unknown operation")
                scene = d["scene"]
                method = d["method"]
                if scene not in SCENES or method not in (
                    "online",
                    "learned",
                    "offline",
                ):
                    raise ValueError("Invalid deployment")
                cfg = obj(job / "status.json", {}).get("provider") or settings()
                if cfg["backend"] == "api" and not os.getenv(cfg["key_env"]):
                    raise ValueError("Missing credential: " + cfg["key_env"])
                args = [sys.executable, "-B", "-m", "roboeden"]
                if method == "offline":
                    phase = d["phase"]
                    if phase not in (*PHASES, "all"):
                        raise ValueError("Unknown stage")
                    args += [
                        "learn",
                        "--scene",
                        scene,
                        "--id",
                        id,
                        *(["--all"] if phase == "all" else ["--phase", phase]),
                    ]
                else:
                    if not isinstance(d["task"], str) or not d["task"].strip():
                        raise ValueError("Enter a task instruction")
                    raw_sec = d.get("seconds", 900)
                    if not isinstance(raw_sec, int) or isinstance(raw_sec, bool) or not 5 <= raw_sec <= 7200:
                        raise ValueError("Time limit must be between 5 and 7200 seconds")
                    args += [
                        "plan",
                        "--method",
                        method,
                        "--scene",
                        scene,
                        "--task",
                        d["task"],
                        "--seconds",
                        str(raw_sec),
                        "--id",
                        id,
                    ]
                    if d.get("pack"):
                        if method != "learned":
                            raise ValueError("Choose RoboEden for a learned pack")
                        pack = Path(d["pack"]).expanduser().resolve(strict=True)
                        from .core import select_pack

                        select_pack(scene, method, pack)
                        args += ["--pack", str(pack)]
                if (id in jobs and jobs[id].poll() is None) or (
                    method != "offline" and job.exists()
                ):
                    raise ValueError("Run ID is in use")
                if method == "offline" and job.exists():
                    prev = obj(job / "status.json", {})
                    if prev.get("status") != "ready" or prev.get("scene") != scene:
                        raise ValueError("Cannot continue this run")
                logs = ROOT / "runs/local/studio"
                logs.mkdir(parents=True, exist_ok=True)
                with (logs / (id + ".log")).open("ab") as out:
                    jobs[id] = subprocess.Popen(
                        args,
                        cwd=ROOT,
                        env=env(),
                        stdin=subprocess.DEVNULL,
                        stdout=out,
                        stderr=out,
                        start_new_session=True,
                    )
                self.send(202, {"id": id})
            except (TypeError, ValueError, OSError, KeyError) as e:
                self.send(400, {"error": str(e)})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"RoboEden Studio: http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
