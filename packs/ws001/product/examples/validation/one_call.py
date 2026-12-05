"""Call one registered action with arguments from a reviewed observation."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(tool, request, output):
    output.mkdir(parents=True, exist_ok=False)
    server = StdioServerParameters(command=sys.executable, args=[
        "-B", "-m", "roboeden_runtime.hosting.launch", "--session-file", "session.json", "--diagnostics"
    ])
    from agent_generated.examples.grasp_and_place.run import roboeden_runtime, roboeden_robot, robot_interface
    import os
    server.env = {"PYTHONPATH": os.pathsep.join(str(Path(mod.__file__).resolve().parent.parent)
                                               for mod in [roboeden_runtime, roboeden_robot, robot_interface])}
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            reply = await session.call_tool(tool, json.loads(request.read_text()))
            for i, item in enumerate(reply.content):
                if item.type == "text":
                    (output / f"text-{i}.txt").write_text(item.text)
                if item.type == "image":
                    (output / f"view-{i}.png").write_bytes(base64.b64decode(item.data))
            if reply.isError:
                raise RuntimeError("MCP reported error; inspect output")
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tool")
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    asyncio.run(run(args.tool, args.request, args.output))
