"""Persistent Codex thread for half-duplex Stage 4 repair handoffs."""

import asyncio
import json
import os
import time

from jsonschema import validate
from mcp.types import CallToolResult

from .._io import atomic_json
from .repair_protocol import CONCLUSION, REPAIR_PROMPT, REPAIR_TOOLS


class RepairAgent:
    def __init__(self, directory, settings):
        self.directory = directory
        self.settings = settings
        self.transport = self.stderr = None
        self.thread = None
        self.broken = False
        self.retry_clock = None

    async def start(self):
        from agent_generated.task_planner import run as product

        settings = self.settings
        env = product.task_environment(self.directory)
        # Separate CODEX_HOME; keep only the selected provider and ordinary tool-free app server.
        config = {
            "model": settings["model"],
            "model_reasoning_effort": settings["reasoning_effort"],
            "model_catalog_json": str(product.model_catalog(settings, self.directory)),
            "web_search": "disabled",
            "project_doc_max_bytes": 0,
            "include_apps_instructions": False,
            "include_environment_context": False,
            "skills.include_instructions": False,
            **{f"features.{name}": False for name in product.DISABLED_FEATURES},
            **product.provider_configuration(settings),
        }
        if os.environ.get("ROBOEDEN_POOL_ATTEMPT"):
            from .request_retry import ONLINE_CAPACITY_RETRY, local_client_env, start_guard
            env = local_client_env(env)
            config["openai_base_url"], self.retry_clock = start_guard(
                self.directory, with_clock=True, capacity_retry=ONLINE_CAPACITY_RETRY)
        self.stderr = (self.directory / "app-server.log").open("w")
        self.transport = product.AppServer(
            product.command_for(config),
            environment=env,
            cwd=self.directory,
            stderr=self.stderr,
        )
        await self.rpc(
            "initialize",
            {
                "clientInfo": {
                    "name": "roboeden_online_skill_repair",
                    "version": "1.0",
                },
                "capabilities": {"experimentalApi": True},
            },
        )
        self.transport.send({"method": "initialized"})
        thread = await self.rpc(
            "thread/start",
            {
                "cwd": str(self.directory),
                "ephemeral": False,
                "environments": [],
                "baseInstructions": REPAIR_PROMPT.strip(),
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "model": settings["model"],
                "dynamicTools": [
                    {
                        "name": name,
                        "description": desc,
                        "inputSchema": schema,
                        "deferLoading": False,
                    }
                    for name, (desc, schema) in REPAIR_TOOLS.items()
                ],
            },
        )
        self.thread = thread["thread"]["id"]
        atomic_json(
            self.directory / "thread.json",
            {"thread_id": self.thread, "model": settings["model"]},
        )

    async def rpc(self, method, params):
        return await asyncio.to_thread(self.transport.request, method, params, 15)

    async def review(self, catalog, check_stop):
        inventory = [{"name": t.name, "description": t.description} for t in catalog]
        await self.turn(
            "Preflight only: review this tool catalog. Do not call tools. "
            "Return a short summary of capability families and readiness, then wait.\n"
            + json.dumps(inventory, ensure_ascii=False),
            check_stop=check_stop,
            seconds=75,
        )

    async def turn(self, text, *, check_stop, dispatch=None, seconds=360):
        if self.broken:
            raise RuntimeError("Repair agent has no usable model thread")
        turn_started = time.monotonic()
        deadline = turn_started + seconds
        turn = await self.rpc(
            "turn/start",
            {
                "threadId": self.thread,
                "input": [{"type": "text", "text": text}],
                "environments": [],
                "effort": self.settings["reasoning_effort"],
                **({"outputSchema": CONCLUSION} if dispatch else {}),
            },
        )
        turn_id = turn["turn"]["id"]
        def decision(label, began):
            with (self.directory / "decision_times.jsonl").open("a") as stream:
                print(json.dumps(dict(turn_id=turn_id, kind="repair" if dispatch else "preflight",
                                      until=label, seconds=time.monotonic() - began)), file=stream)

        began = time.monotonic()
        final = ""
        try:
            while True:
                check_stop()
                now = time.monotonic()
                remaining = deadline - now
                if self.retry_clock is not None:
                    remaining += self.retry_clock.excluded_since(turn_started, now)
                if remaining <= 0:
                    raise TimeoutError("Repair turn reached its time limit")
                try:
                    record = await asyncio.to_thread(
                        self.transport.receive, min(0.35, remaining)
                    )
                except TimeoutError:
                    continue
                method, params = record.get("method"), record.get("params", {})
                if "id" in record and method:
                    try:
                        if (
                            method != "item/tool/call"
                            or not dispatch
                            or params.get("threadId") != self.thread
                            or params.get("turnId") != turn_id
                        ):
                            raise ValueError("No tools are authorized on this turn")
                        name, arguments = params["tool"], params["arguments"]
                        validate(arguments, REPAIR_TOOLS[name][1])
                        decision(name, began)
                        result = await dispatch(name, arguments)
                        if not isinstance(result, CallToolResult):
                            raise TypeError("Expected a standard MCP result")
                        response = dynamic_response(result)
                    except Exception as error:  # noqa: BLE001 - report tool failures to the model
                        response = {
                            "success": False,
                            "contentItems": [
                                {"type": "inputText", "text": str(error)[:500]}
                            ],
                        }
                    self.transport.send({"id": record["id"], "result": response})
                    began = time.monotonic()
                    continue
                if params.get("threadId") != self.thread:
                    continue
                if (
                    method == "item/completed"
                    and params["item"].get("type") == "agentMessage"
                ):
                    final = params["item"]["text"]
                if method == "turn/completed" and params["turn"]["id"] == turn_id:
                    decision("turn_end", began)
                    if params["turn"]["status"] != "completed":
                        raise RuntimeError("Repair model turn did not complete")
                    if dispatch:
                        answer = json.loads(final)
                        validate(answer, CONCLUSION)
                        return answer
                    atomic_json(self.directory / "preflight.json", {"summary": final})
                    return None
        except BaseException:
            self.broken = True
            raise

    async def close(self):
        if self.transport is not None:
            await asyncio.to_thread(self.transport.close)
        if self.stderr is not None:
            self.stderr.close()


def dynamic_response(result):
    items = []
    for block in result.content:
        if block.type == "text":
            items.append({"type": "inputText", "text": block.text})
        elif block.type == "image":
            items.append(
                {
                    "type": "inputImage",
                    "imageUrl": f"data:{block.mimeType};base64,{block.data}",
                }
            )
    return {"success": not result.isError, "contentItems": items}
