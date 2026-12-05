"""Vision inference with the isolated host login and only explicitly scoped MCP tools."""

import os
import json
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .visuals import label

from stages.task_development.agent_generated.task_planner.run import DISABLED_FEATURES, command_for, model_catalog, task_environment
from stages.task_development.agent_generated.task_planner.transport import AppServer

from .check_tools import binding
from .model_request import evidence_bytes


def complete(prompt, images, model, timeout, reasoning_effort, *, trace=None):
    settings = {"model_provider": "openai", "forced_login_method": "chatgpt",
                "web_search": "disabled", "project_doc_max_bytes": 0, "skills.include_instructions": False,
                "include_apps_instructions": False, "include_environment_context": False,
                **{f"features.{name}": False for name in DISABLED_FEATURES}}
    if os.getenv("ROBOEDEN_PROVIDER_MODE") == "api":
        settings.pop("forced_login_method", None)
        from roboeden_runtime.provider import overrides
        settings.update(overrides())
    with TemporaryDirectory(prefix="roboeden-imagine-") as tmp:
        directory = Path(tmp)
        env = task_environment(directory)
        for key in ("CODEX_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_BASE_URL"):
            if key != os.getenv("ROBOEDEN_PROVIDER_KEY_NAME"):
                env.pop(key, None)
        checker = binding(prompt)
        tool_config = {}
        checks = directory / "object-checks.jsonl"
        if checker is not None:
            if os.getenv("ROBOEDEN_PROVIDER_MODE") != "api":
                settings["model_catalog_json"] = str(model_catalog({"model": model}, directory))
            mcp, scope, receipt_key, _ = checker
            inventory = directory / "inventory.json"
            inventory.write_text(json.dumps(scope))
            prefix = f"mcp_servers.{mcp.SERVER}"
            tool_config = {f"{prefix}.command": sys.executable,
                           f"{prefix}.args": ["-I", str(Path(mcp.__file__).resolve()),
                                              "--inventory", str(inventory), "--checks", str(checks)],
                           f"{prefix}.enabled_tools": [mcp.TOOL],
                           f"{prefix}.tools.{mcp.TOOL}.approval_mode": "approve",
                           f"{prefix}.required": True}
        content = []
        for i, (camera, data) in enumerate(images):
            path = directory / f"{i}.png"
            path.write_bytes(data)
            if camera:
                content.append(dict(type="text", text=label(camera)))
            content.append(dict(type="localImage", path=str(path)))
        for i, ref in enumerate(prompt.get("evidence_images", [])):
            extension = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[ref["content_type"]]
            path = directory / f"evidence-{i}{extension}"
            path.write_bytes(evidence_bytes(ref))
            content.extend([dict(type="text", text="Evidence image " + ref["id"]),
                            dict(type="localImage", path=str(path))])
        content.append(dict(type="text", text=prompt["user"]))
        server = AppServer(command_for(settings), environment=env, cwd=directory, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + timeout
        def request(method, params):
            return server.request(method, params, timeout=deadline-time.monotonic())
        try:
            request("initialize", dict(clientInfo=dict(name="roboeden_task_design", version="1"),
                                       capabilities=dict(experimentalApi=True)))
            server.send(dict(method="initialized"))
            thread = request("thread/start", dict(model=model, cwd=tmp, ephemeral=True, environments=[],
                             baseInstructions=prompt["system"], config=tool_config, approvalPolicy="never", sandbox="read-only"))
            tid = thread["thread"]["id"]
            if checker is not None:
                discovery = request("mcpServerStatus/list", dict(threadId=tid, serverName=mcp.SERVER))
                active = [row for row in discovery["data"] if row.get("tools")]
                if (len(active) != 1 or active[0]["name"] != mcp.SERVER
                        or active[0].get("runtimeStatus") != "connected" or active[0].get("toolsError")):
                    raise ValueError("Scene MCP not connected")
                tools = active[0]["tools"]
                exposed = set(tools) if isinstance(tools, dict) else {tool["name"] for tool in tools}
                if exposed != {mcp.TOOL}:
                    raise ValueError("Unexpected scene MCP tool list")
            params = dict(threadId=tid, input=content, environments=[])
            if reasoning_effort != "default":
                params["effort"] = reasoning_effort
            turn = request("turn/start", params)["turn"]["id"]
            if trace:
                trace.emit("session", thread_id=tid, turn_id=turn, resolved_model=thread["model"])
                if checker is not None:
                    trace.emit("tools_available", server=mcp.SERVER, tools=tools)
            raw = None
            while time.monotonic() < deadline:
                msg = server.receive(deadline-time.monotonic())
                method, params = msg.get("method"), msg.get("params", {})
                if method and "id" in msg:
                    server.reject(msg)
                    raise RuntimeError("Unexpected client-side request during vision inference")
                if params.get("threadId") != tid:
                    continue
                if trace and params.get("turnId") == turn:
                    item = params.get("item", {})
                    if method in ("item/started", "item/completed") and item.get("type") == "mcpToolCall":
                        trace.emit("tool_call" if method == "item/started" else "tool_result",
                                   **{k: item[k] for k in ("id", "server", "tool", "arguments", "result", "error",
                                                          "status", "durationMs") if k in item})
                    elif method == "item/completed" and item.get("type") == "agentMessage":
                        trace.emit("assistant", id=item.get("id"), phase=item.get("phase"), text=item["text"])
                    elif method == "item/agentMessage/delta":
                        trace.emit("assistant_delta", id=params.get("itemId"), text=params.get("delta"))
                if method == "item/completed" and params.get("turnId") == turn and params["item"]["type"] == "agentMessage":
                    raw = params["item"]["text"]
                if method == "turn/completed" and params["turn"]["id"] == turn:
                    if params["turn"]["status"] != "completed" or raw is None:
                        raise ValueError("Vision request did not complete: " + str(params["turn"].get("error")))
                    metadata = dict(model=thread["model"], finish_reason="stop", backend="codex_responses" if os.getenv("ROBOEDEN_PROVIDER_MODE") == "api" else "codex_login", usage=None)
                    if checker is not None:
                        metadata[receipt_key] = [json.loads(line) for line in checks.read_text().splitlines()] if checks.exists() else []
                    return raw, metadata
            raise TimeoutError("Design request timed out")
        finally:
            server.close()
