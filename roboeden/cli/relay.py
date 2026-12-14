"""Short-lived Responses relay for isolated coding stages. Never mount an upstream key."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import compare_digest, token_urlsafe
import json
from urllib.parse import urlsplit
from threading import Thread
import httpx


@contextmanager
def stage_environment(cfg, base):
    e = dict(
        base,
        ROBOEDEN_PROVIDER_MODE=cfg["backend"],
        ROBOEDEN_CODEX_BASE_URL=cfg["codex_base_url"],
        ROBOEDEN_PUBLIC_MODEL=cfg["model"],
        ROBOEDEN_PUBLIC_EFFORT=cfg["effort"],
        ROBOEDEN_PUBLIC_JOB="1",
    )
    if cfg["backend"] != "api":
        yield e
        return
    key = e.pop(cfg["key_env"], None)
    if not key:
        raise ValueError("Missing API credential: " + cfg["key_env"])
    access = token_urlsafe(32)

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path not in (
                "/v1/responses",
                "/v1/responses/compact",
            ) or not compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + access
            ):
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32 * 1024 * 1024:
                    return self.send_error(413)
                data = self.rfile.read(length)
                if self.headers.get("Content-Encoding") == "zstd":
                    import zstandard

                    with zstandard.ZstdDecompressor().stream_reader(data) as stream:
                        data = stream.read(32 * 1024 * 1024 + 1)
                    if len(data) > 32 * 1024 * 1024:
                        return self.send_error(413)
                elif self.headers.get("Content-Encoding", "identity") != "identity":
                    return self.send_error(415)
                if json.loads(data).get("model") != cfg["model"]:
                    return self.send_error(400)
            except (KeyError, ValueError):
                return self.send_error(400)
            try:
                with (
                    httpx.Client(
                        timeout=600,
                        follow_redirects=False,
                        trust_env=urlsplit(cfg["api_base_url"]).hostname
                        not in ("localhost", "127.0.0.1", "::1"),
                    ) as client,
                    client.stream(
                        "POST",
                        cfg["api_base_url"].rstrip("/") + self.path.removeprefix("/v1"),
                        headers={
                            "Authorization": "Bearer " + key,
                            "Content-Type": "application/json",
                            "Accept": "text/event-stream, application/json",
                        },
                        content=data,
                    ) as resp,
                ):
                    self.send_response(resp.status_code)
                    self.send_header(
                        "Content-Type",
                        resp.headers.get("content-type", "application/json"),
                    )
                    self.end_headers()
                    for block in resp.iter_bytes():
                        self.wfile.write(block)
                        self.wfile.flush()
            except (OSError, httpx.HTTPError):
                self.close_connection = True

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        e.update(
            ROBOEDEN_PROVIDER_URL=f"http://127.0.0.1:{server.server_port}/v1",
            ROBOEDEN_PROVIDER_KEY_NAME="EDEN_STAGE_LEASE",
            EDEN_STAGE_LEASE=access,
        )
        try:
            yield e
        finally:
            server.shutdown()
            thread.join()
