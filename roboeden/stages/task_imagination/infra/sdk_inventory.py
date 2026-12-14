"""Expose the same scene-scoped MCP to SDK models through Chat Completions tools."""

import asyncio
import json
import time

from mcp.server.fastmcp.exceptions import ToolError


def complete_checked(client, options, messages, checker, timeout, trace):
    checks, usage = [], []
    mcp, scope, receipt_key, arg_key = checker
    server = mcp.create_server(scope, checks.append)
    tool, = asyncio.run(server.list_tools())
    spec = dict(type="function", function=dict(name=tool.name, description=tool.description,
                                               parameters=tool.inputSchema))
    trace.emit("tools_available", tools=[spec])
    deadline = time.monotonic() + timeout
    for _ in range(12):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Scene check timed out")
        response = client.chat.completions.create(**options, messages=messages, tools=[spec], timeout=remaining)
        if response.usage:
            usage.append(response.usage.model_dump())
        choice = response.choices[0]
        message = choice.message
        if choice.finish_reason != "tool_calls":
            totals = {key: sum(item.get(key, 0) for item in usage)
                      for key in ("prompt_tokens", "completion_tokens", "total_tokens")} if usage else None
            trace.emit("assistant", text=message.content or "")
            return message.content or "", dict(model=response.model, usage=totals, finish_reason=choice.finish_reason,
                                               **{receipt_key: checks})
        messages.append(message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
        if getattr(message, "content", None):
            trace.emit("assistant", text=message.content)
        for call in message.tool_calls:
            trace.emit("tool_call", id=call.id, tool=call.function.name, arguments=call.function.arguments)
            if call.function.name != mcp.TOOL:
                raise ValueError("Unexpected tool in scene request")
            try:
                args = json.loads(call.function.arguments)
                if not isinstance(args, dict) or set(args) != {arg_key}:
                    raise ValueError("Unexpected tool arguments")
                blocks = asyncio.run(server.call_tool(mcp.TOOL, args))
                result = blocks[0].text
            except (ValueError, ToolError) as exc:
                result = json.dumps({"ok": False, "error": str(exc)})
            trace.emit("tool_result", id=call.id, tool=call.function.name, result=result)
            messages.append(dict(role="tool", tool_call_id=call.id, content=result))
    raise ValueError("Scene request exceeded the self-check round limit")
