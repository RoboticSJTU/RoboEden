"""Call the installed skills MCP; the scene host runs separately."""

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
from roboeden_runtime.hosting.session import default_session_file
import robot_interface


async def call(session, tool, arguments):
    reply = await session.call_tool(tool, arguments)
    if reply.isError:
        raise RuntimeError(str(reply.content))
    feedback = json.loads(next(item.text for item in reply.content if item.type == "text"))
    print(json.dumps(dict(tool=tool, **feedback)), flush=True)
    return feedback, reply


async def run(args):
    # Expose only the loaded runtime packages when the client runs from a checkout.
    runtime_paths = (Path(module.__file__).resolve().parent.parent
                     for module in (roboeden_runtime, roboeden_robot, robot_interface))
    parameters = StdioServerParameters(
        command=sys.executable,
        env={"PYTHONPATH": os.pathsep.join(map(str, runtime_paths))},
        args=[
            "-P",
            "-s",
            "-B",
            "-m",
            "roboeden_runtime.hosting.launch",
            "--session-file",
            str(args.session_file),
        ],
    )
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()

            actions = ["grasp_with_vertical_lift" if args.action == "chain" else args.action]
            if args.action == "chain":
                actions.append("place_on_horizontal_surface")
            results = []
            for action in actions:
                request = (
                    dict(destination=args.destination, destination_hints=args.destination_hints)
                    if action in ("place_on_horizontal_surface", "stack_held_dish", "place_on_plate")
                    else dict(target_prompt=args.target, target_hints=args.target_hints)
                )
                feedback, reply = await call(session, action, request)
                results.append(feedback)
                for index, item in enumerate(reply.content):
                    if item.type == "image":
                        (args.output / f"{action}_image_{index}.png").write_bytes(
                            base64.b64decode(item.data)
                        )
                if feedback["status"] != "completed":
                    break
            (args.output / "result.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action", choices=["grasp_with_vertical_lift", "chain", "stack_held_dish", "place_on_horizontal_surface", "place_on_plate"], required=True)
    parser.add_argument("--target", default="blue bowl")
    parser.add_argument("--target-hints", type=json.loads,
                        help="Nonempty JSON box list from current camera images")
    parser.add_argument("--destination-hints", type=json.loads,
                        help="Nonempty JSON box list; required for chain, use a fixed camera")
    parser.add_argument("--destination")
    parser.add_argument("--session-file", type=Path, default=default_session_file())
    args = parser.parse_args()
    if ((args.action in ("chain", "grasp_with_vertical_lift") and not args.target_hints)
            or (args.action in ("chain", "stack_held_dish", "place_on_horizontal_surface", "place_on_plate") and not args.destination_hints)):
        parser.error("Provide nonempty target boxes and, for chain, destination boxes")
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
