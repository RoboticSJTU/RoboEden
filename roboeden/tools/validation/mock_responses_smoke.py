"""Optional live simulator + deterministic HTTP transport check. Not a VLM evaluation."""

import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tempfile import TemporaryDirectory
import threading
import uuid
from roboeden.cli.core import ROOT, DEFAULT, atomic, env, settings_file
from roboeden.cli.learn import export_product
from roboeden.cli.plan import run
import sys
from unittest.mock import patch


def main():
    sys.path[:0] = env()["PYTHONPATH"].split(os.pathsep)
    calls = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if (
                self.path != "/v1/responses"
                or self.headers.get("Authorization") != "Bearer fixture-only"
            ):
                return self.send_error(403)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Content-Encoding") == "zstd":
                import zstandard

                body = zstandard.ZstdDecompressor().stream_reader(body).read()
            data = json.loads(body)
            calls.append(
                dict(
                    path=self.path,
                    model=data["model"],
                    images=b"input_image" in body,
                    tools=bool(data.get("tools")),
                )
            )
            answer = json.dumps(
                {
                    "status": "completed",
                    "reason": "Transport fixture acknowledged the request. No action requested.",
                }
            )
            item = dict(
                id="msg_fixture",
                type="message",
                role="assistant",
                status="completed",
                content=[dict(type="output_text", text=answer, annotations=[])],
            )
            resp = dict(
                id="resp_fixture",
                object="response",
                model=data["model"],
                status="completed",
                output=[item],
                usage=dict(input_tokens=1, output_tokens=1, total_tokens=2),
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event, more in [
                (
                    "response.created",
                    dict(response={**resp, "output": [], "status": "in_progress"}),
                ),
                (
                    "response.output_item.added",
                    dict(
                        output_index=0,
                        item={**item, "status": "in_progress", "content": []},
                    ),
                ),
                (
                    "response.output_text.delta",
                    dict(
                        item_id=item["id"],
                        output_index=0,
                        content_index=0,
                        delta=answer,
                    ),
                ),
                ("response.output_item.done", dict(output_index=0, item=item)),
                ("response.completed", dict(response=resp)),
            ]:
                self.wfile.write(
                    (
                        "event: "
                        + event
                        + "\ndata: "
                        + json.dumps(dict(type=event, **more))
                        + "\n\n"
                    ).encode()
                )
                self.wfile.flush()

    job_id = "transport-" + uuid.uuid4().hex[:8]
    base = ROOT / "runs/local/verification"
    base.mkdir(parents=True, exist_ok=True)
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server,
        TemporaryDirectory(dir=base) as temp,
        patch.dict(
            os.environ,
            {
                "XDG_CONFIG_HOME": temp,
                "XDG_STATE_HOME": temp,
                "EDEN_TEST_KEY": "fixture-only",
            },
        ),
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = dict(
                DEFAULT,
                backend="api",
                api_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                key_env="EDEN_TEST_KEY",
                model="fixture-vision",
            )
            atomic(settings_file(), cfg)
            pack = Path(temp) / "arbitrary" / "my-pack"
            export_product(
                ROOT / "runtime/packs/ws001/product", pack, "ws001", "round-trip-test"
            )
            job = run(
                "ws001",
                "learned",
                "Transport fixture; read the initial observation only.",
                job_id,
                pack=pack,
                seconds=35,
            )
            if (
                not calls
                or not calls[-1]["images"]
                or not calls[-1]["tools"]
                or json.loads((job / "status.json").read_text())["planner_result"]
                != "completed"
            ):
                raise RuntimeError("Incomplete fixture exchange")
            atomic(
                base / "responses-smoke.json",
                dict(
                    kind="mock_endpoint_real_planner",
                    calls=calls,
                    run=job_id,
                    local_pack=True,
                ),
            )
            print(calls)
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
