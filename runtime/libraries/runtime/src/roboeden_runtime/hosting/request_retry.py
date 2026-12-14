"""Run-local Responses transport guard. No prompts, credentials or tool payloads are logged."""
import asyncio
import concurrent.futures
import json
import os
from pathlib import Path
import secrets
import threading
import time
from urllib.request import getproxies, proxy_bypass
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web

UPSTREAM = "https://chatgpt.com/backend-api/codex"
FIRST_OUTPUT = 60
ONLINE_CAPACITY_RETRY = 60
VISIBLE = {"message", "function_call", "custom_tool_call", "computer_call", "web_search_call"}
HOP = {"host", "connection", "upgrade", "transfer-encoding", "content-length",
       "keep-alive", "proxy-authorization", "proxy-authenticate", "te", "trailer"}


def headers(items):
    return [(k, v) for k, v in items if k.lower() not in HOP and not k.lower().startswith("sec-websocket-")]


class TrialClock:
    def __init__(self, directory):
        self.file = Path(directory) / "request_retries.jsonl"
        self.pending = self.recovering = False
        self.wait_file = self.file.with_name("request_waiting.json")
        self.spans = []
        self.failed_since = None

    def waiting(self, sent=None):
        if sent is None:
            self.wait_file.unlink(missing_ok=True)
        else:
            tmp = self.wait_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(sent))
            tmp.replace(self.wait_file)

    def excluded_since(self, start, end):
        spans = list(self.spans)
        if self.failed_since is not None:
            spans.append((self.failed_since, end))
        return sum(max(0, min(end,b) - max(start,a)) for a,b in spans)

    def answered(self):
        if self.recovering and not self.pending:
            self.event("answered")
            self.recovering = False

    def event(self, kind, **fields):
        with self.file.open("a", encoding="utf-8") as out:
            print(json.dumps(dict(kind=kind, wall=time.time(), mono=time.monotonic(), **fields)), file=out)

    def send(self):
        sent = time.time(), time.monotonic()
        if self.pending:
            self.event("resend", start=sent)
            self.spans.append((self.failed_since, sent[1]))
            self.failed_since = None
            self.pending = False
        self.waiting(sent)
        return sent

    def fail(self, sent, reason):
        if sent and not self.pending:
            self.event("failed", start=sent, reason=reason)
            self.pending = self.recovering = True
            self.failed_since = sent[1]
            self.waiting()


def classify(data):
    kind = data.get("type", "")
    if kind in {"error", "response.failed", "response.incomplete"}:
        error = data.get("error") or (data.get("response") or {}).get("error") or data
        if "selected model is at capacity" in json.dumps(error).lower():
            return "capacity"
        return "end"
    if kind in {"response.completed", "response.done"}: return "success"
    if kind == "response.cancelled": return "end"
    if (kind in {"response.output_item.added", "response.output_item.done"}
        and data.get("item", {}).get("type") in VISIBLE) or kind.startswith((
            "response.output_text.", "response.function_call_arguments.", "response.custom_tool_call_input.")):
        return "visible"


def online_capacity_event(data, seconds):
    """Set Codex's same-turn overload retry hint; leave all other errors alone."""
    if seconds is None or not isinstance(data, dict):
        return False
    if data.get("type") not in {"response.failed", "error"}:
        return False
    response = data.get("response") if data.get("type") == "response.failed" else data
    error = response.get("error") if isinstance(response, dict) else None
    if not isinstance(error, dict) or error.get("code") != "server_is_overloaded":
        return False
    # The CLI reads nested error headers, or event headers on WS error frames.
    targets = [error] + ([data] if "headers" in data else [])
    if any(not isinstance(obj.get("headers", {}), dict) for obj in targets):
        return False
    for obj in targets:
        hdr = obj.get("headers", {})
        obj["headers"] = {k: v for k, v in hdr.items()
                          if k.lower() not in {"retry-after", "retry-after-ms"}}
        obj["headers"]["retry-after"] = str(seconds)
    return True


class Guard:
    def __init__(self, directory, upstream=UPSTREAM, limit=FIRST_OUTPUT, *, compactions=None, slow_wait=None, capacity_retry=None):
        self.capacity_retry = capacity_retry
        self.slow_wait = slow_wait
        self.wait_log = Path(directory) / "online_first_output_waits.jsonl"
        self.native_wait_log = None
        self.tier_log = None
        self.clock = TrialClock(directory)
        self.compactions = compactions
        self.upstream, self.limit = upstream, limit
        self.route = "/" + secrets.token_hex(24)
        host = urlsplit(upstream).hostname
        self.proxy = None if proxy_bypass(host) else getproxies().get(urlsplit(upstream).scheme)

    def observe_response(self, data):
        if self.tier_log and data.get("type") in {"response.done", "response.completed"}:
            response = data.get("response") or {}
            with self.tier_log.open("a") as out:
                print(json.dumps(dict(model=response.get("model"), service_tier=response.get("service_tier"))), file=out)
        return classify(data)

    def native_event(self, kind, sent):
        if self.native_wait_log is not None and sent is not None:
            with self.native_wait_log.open("a") as out:
                print(json.dumps(dict(kind=kind, start=sent[1], mono=time.monotonic())), file=out)

    def wait_event(self, kind, sent):
        if self.slow_wait is not None and sent is not None:
            with self.wait_log.open("a") as out:
                print(json.dumps(dict(kind=kind, start=sent[0], wall=time.time(),
                                      threshold=self.slow_wait)), file=out)

    async def start(self):
        self.client = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30), auto_decompress=False)
        app = web.Application(client_max_size=256*1024**2, handler_args={"auto_decompress": False})
        app.router.add_route("*", self.route + "/{path:.*}", self.handle)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        return f"http://127.0.0.1:{self.runner.addresses[0][1]}{self.route}"

    async def close(self):
        await self.runner.cleanup()
        await self.client.close()

    async def handle(self, req):
        path = req.match_info["path"]
        if path not in {"responses", "responses/compact", "models"} or req.headers.get("Origin"):
            raise web.HTTPNotFound()
        url = self.upstream + "/" + path
        hdr = headers(req.headers.items())
        if req.method == "GET" and path == "responses" and req.headers.get("Upgrade", "").lower() == "websocket":
            return await self.websocket(req, url, hdr)
        if req.method not in {"GET", "POST"}:
            raise web.HTTPMethodNotAllowed(req.method, ["GET", "POST"])
        # Ask for plain SSE so first visible output can be distinguished from heartbeats.
        hdr = [(k,v) for k,v in hdr if k.lower() != "accept-encoding"] + [("Accept-Encoding", "identity")]
        body = await req.read()
        tracked = path == "responses" and req.method == "POST"
        compact_item = None
        if path == "responses/compact" and req.method == "POST" and self.compactions is not None:
            compact_item = {"item": {"type": "contextCompaction", "id": secrets.token_hex(12)}}
            self.compactions.observe({"method": "item/started", "params": compact_item})
        sent = self.clock.send() if tracked else None
        self.native_event("start", sent)
        native_pending = sent
        self.wait_event("start", sent)
        waiting = sent
        online_timer = None
        try:
            async with asyncio.timeout(self.limit if tracked and self.compactions is None and self.slow_wait is None else None) as deadline:
                if tracked and self.compactions is not None and self.slow_wait is None:
                    loop = asyncio.get_running_loop()
                    def check():
                        nonlocal online_timer
                        left = self.limit - self.compactions.outside(sent[1])
                        if left > 0:
                            online_timer = loop.call_later(left, check)
                        else:
                            deadline.reschedule(loop.time())
                    online_timer = loop.call_later(self.limit, check)
                async with self.client.request(req.method, url, headers=hdr, params=req.query, data=body,
                                               proxy=self.proxy, allow_redirects=False) as up:
                    result = web.StreamResponse(status=up.status, headers=headers(up.headers.items()))
                    if up.status >= 400 or not tracked or "event-stream" not in up.headers.get("Content-Type", ""):
                        data = await up.read()
                        if tracked and up.status >= 400 and b"selected model is at capacity" in data.lower():
                            self.clock.fail(sent, "capacity")
                        await result.prepare(req)
                        await result.write(data)
                        return result
                    await result.prepare(req)
                    async for line in up.content:
                        if line.startswith(b"data:"):
                            try:
                                data = json.loads(line[5:])
                                event = self.observe_response(data)
                                if online_capacity_event(data, self.capacity_retry):
                                    line = b"data: " + json.dumps(data).encode() + b"\n"
                                    event = "capacity"
                            except (ValueError, AttributeError): event = None
                            if event in {"visible", "success", "end", "capacity"}:
                                self.native_event("end", native_pending)
                                native_pending = None
                            if event == "capacity": self.clock.fail(sent, "capacity")
                            if event in {"visible", "success"}: self.clock.answered()
                            if event and waiting is not None:
                                self.wait_event("end", waiting)
                                waiting = None
                            if event:
                                if online_timer: online_timer.cancel()
                                deadline.reschedule(None)
                                self.clock.waiting()
                        await result.write(line)
                    return result
        except TimeoutError:
            if tracked and deadline.expired():
                self.clock.fail(sent, "first_output_timeout")
                if req.transport: req.transport.abort()  # Codex reconnects in its existing turn.
            raise web.HTTPGatewayTimeout()
        finally:
            self.native_event("end", native_pending)
            self.wait_event("end", waiting)
            if online_timer: online_timer.cancel()
            if compact_item is not None:
                self.compactions.observe({"method": "item/completed", "params": compact_item})
            if tracked: self.clock.waiting()

    async def websocket(self, req, url, hdr):
        # Codex owns auth, response IDs, full-context reconstruction and provider backoff.
        # Closing this one model stream must never interrupt the app-server turn or an MCP call.
        from aiohttp import WSServerHandshakeError
        try:
            up = await self.client.ws_connect(url, headers=hdr, proxy=self.proxy, max_msg_size=0)
        except WSServerHandshakeError as error:
            return web.Response(status=error.status, headers=headers((error.headers or {}).items()))
        down = web.WebSocketResponse(max_msg_size=0)
        timer = None
        sent = None
        waiting = None
        expired = asyncio.Event()
        def clear():
            nonlocal timer
            if timer:
                timer.cancel()
                timer = None
        def timeout():
            nonlocal timer
            if self.compactions is not None and sent:
                left = self.limit - self.compactions.outside(sent[1])
                if left > 0:
                    timer = asyncio.get_running_loop().call_later(left, timeout)
                    return
            self.clock.fail(sent, "first_output_timeout")
            expired.set()
        async def pump(src, dest, outbound):
            nonlocal sent, timer, waiting
            async for msg in src:
                if expired.is_set(): break
                if msg.type not in (WSMsgType.TEXT, WSMsgType.BINARY): break
                try: data = json.loads(msg.data)
                except (ValueError, UnicodeError): data = {}
                payload = msg.data
                if outbound and data.get("type") == "response.create" and data.get("generate") is not False:
                    clear()
                    self.wait_event("end", waiting)
                    self.native_event("end", waiting)
                    sent = waiting = self.clock.send()
                    self.native_event("start", sent)
                    self.wait_event("start", waiting)
                    if self.slow_wait is None:
                        timer = asyncio.get_running_loop().call_later(self.limit, timeout)
                elif not outbound:
                    event = self.observe_response(data)
                    if online_capacity_event(data, self.capacity_retry):
                        event = "capacity"
                        payload = json.dumps(data)
                        if msg.type == WSMsgType.BINARY:
                            payload = payload.encode()
                    if event == "capacity": self.clock.fail(sent, "capacity")
                    if sent and event in {"visible", "success"}: self.clock.answered()
                    if event and waiting is not None:
                        self.native_event("end", waiting)
                        self.wait_event("end", waiting)
                        waiting = None
                    if event:
                        clear()
                        if sent: self.clock.waiting()
                    if event in {"end", "success", "capacity"}:
                        sent = None
                if msg.type == WSMsgType.TEXT: await dest.send_str(payload)
                else: await dest.send_bytes(payload)
        jobs = []
        try:
            # Forward provider handshake metadata (routing/turn state), never proxy hop headers.
            for k,v in headers(up._response.headers.items()):
                if k.lower().startswith(("x-", "openai-")): down.headers.add(k,v)
            await down.prepare(req)
            jobs = [asyncio.create_task(c) for c in (pump(down, up, True), pump(up, down, False), expired.wait())]
            await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self.native_event("end", waiting)
            self.wait_event("end", waiting)
            clear()
            if sent: self.clock.waiting()
            for j in jobs: j.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            await asyncio.gather(up.close(), down.close(code=1011 if expired.is_set() else 1000))
        return down


def native_first_output_log(directory, *, count_slow_first_output):
    # Only the legacy ledger is consumed as a clock deduction. Keep latency
    # observations under both policies without changing already-running readers.
    name = "native_first_output_diagnostics.jsonl" if count_slow_first_output else "native_response_waits.jsonl"
    return Path(directory) / name


def start_guard(directory, *, with_clock=False, compactions=None, slow_wait=None,
                native_fast=False, count_slow_first_output=False, capacity_retry=None):
    """Own a loopback-only transport for a single agent process and role."""
    result = concurrent.futures.Future()
    def serve():
        async def run():
            guard = Guard(directory, compactions=compactions, slow_wait=slow_wait, capacity_retry=capacity_retry)
            if native_fast:
                guard.native_wait_log = native_first_output_log(
                    directory, count_slow_first_output=count_slow_first_output)
                guard.tier_log = Path(directory) / "codex_service_tiers.jsonl"
            try:
                url = await guard.start()
                result.set_result((url, guard.clock) if with_clock else url)
            except Exception as exc:
                result.set_exception(exc)
                return
            await asyncio.Event().wait()
        asyncio.run(run())
    threading.Thread(target=serve, daemon=True, name="responses-guard").start()
    return result.result(timeout=10)


def local_client_env(env):
    # Never send a signed local handshake to an environment-configured HTTP proxy.
    env = dict(env)
    bypass = ",".join(dict.fromkeys(part for k in ("no_proxy", "NO_PROXY")
                                    for part in env.get(k, "").split(",") if part))
    env["no_proxy"] = env["NO_PROXY"] = ",".join(filter(None, (bypass, "127.0.0.1", "localhost")))
    return env


def install(product, directory):
    if not os.environ.get("ROBOEDEN_POOL_ATTEMPT"):
        return
    environment = product.task_environment
    product.task_environment = lambda output: local_client_env(environment(output))
    original = product.command_for
    compactions = None
    if os.environ.get("ROBOEDEN_RERUN") == "throughput-pool-online":
        from .online_compaction import Compactions
        compactions = Compactions(directory)
        class OnlineAppServer(product.AppServer):
            def receive(self, timeout):
                message = super().receive(timeout)
                compactions.observe(message)
                return message
        product.AppServer = OnlineAppServer
    def command(config):
        if "model_provider" in config:
            raise ValueError("The request guard requires the signed-in built-in provider")
        url = start_guard(directory, compactions=compactions,
                          slow_wait=10 if compactions is not None else None,
                          capacity_retry=ONLINE_CAPACITY_RETRY if compactions is not None else None)
        return original({**config, "openai_base_url": url})
    product.command_for = command
