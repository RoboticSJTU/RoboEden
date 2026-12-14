"""Issue one named public skill call and retain its returned observations."""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import roboeden_robot
import roboeden_runtime
import robot_interface


async def run(tool, arguments, output):
    output.mkdir(parents=True, exist_ok=False)
    source_roots = [Path(module.__file__).resolve().parents[1] for module in
                    (roboeden_robot, roboeden_runtime, robot_interface)]
    parameters = StdioServerParameters(command=sys.executable,
        env={"PYTHONPATH": os.pathsep.join(map(str, source_roots))},
        args=["-P", "-s", "-B", "-m", "roboeden_runtime.hosting.launch",
              "--diagnostics", "--session-file", str(Path("session.json").resolve())])
    async with stdio_client(parameters) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            response = await session.call_tool(tool, arguments)
            for index, item in enumerate(response.content):
                if item.type == "image":
                    (output / f"image-{index}.png").write_bytes(base64.b64decode(item.data))
                elif item.type == "text":
                    (output / f"feedback-{index}.txt").write_text(item.text)
                    print(item.text, flush=True)
            if response.isError:
                raise RuntimeError("Public skill call failed; inspect returned feedback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    parser.add_argument("arguments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.tool, json.loads(args.arguments.read_text()), args.output))
