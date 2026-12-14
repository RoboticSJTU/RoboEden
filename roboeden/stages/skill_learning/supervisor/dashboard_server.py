"""Serve only public artifacts; a campaign pause never owns this listener."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import os
import subprocess
import sys
import time
from urllib.parse import urlsplit

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path != "/campaign-status.json":
            return super().do_GET()
        root = Path(self.directory).parent
        body = json.dumps({"paused": (root / "pause.request").exists()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def listen(root, bind, port):
    from .service import exclusive

    with (
        exclusive(root / "dashboard.lock"),
        ThreadingHTTPServer(
            (bind, port), partial(Handler, directory=str(root / "public"))
        ) as server,
    ):
        write_atomic(
            root / "dashboard.json",
            dict(
                pid=os.getpid(),
                ticks=process_identity(os.getpid()),
                bind=bind,
                port=server.server_port,
            ),
        )
        server.serve_forever()


def ensure(root, bind, port):
    path = root / "dashboard.json"

    def endpoint():
        record = read_json(path) if path.is_file() else {}
        if record.get("ticks") and process_identity(record["pid"]) == record["ticks"]:
            if record["bind"] != bind or port not in (0, record["port"]):
                raise ValueError("Existing campaign dashboard uses a different address")
            return record["port"]

    published = endpoint()
    if published:
        return published
    with (root / "dashboard.log").open("ab") as log:
        p = subprocess.Popen(
            [
                sys.executable,
                "-m",
                __package__,
                "dashboard",
                str(root),
                "--bind",
                bind,
                "--port",
                str(port),
            ],
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    for _ in range(100):
        if published := endpoint():
            return published
        if p.poll() is not None:
            raise RuntimeError("Dashboard failed to bind; see dashboard.log")
        time.sleep(0.1)
    raise TimeoutError("Dashboard did not become ready")
