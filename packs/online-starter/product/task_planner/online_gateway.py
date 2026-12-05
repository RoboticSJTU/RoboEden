"""Trusted MCP gateway for online authoring and isolated, one-at-a-time execution."""

import ast
import base64
from io import BytesIO
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool
from roboeden_runtime.action_gate import admit
from roboeden_runtime.hosting.isolation import isolated_worker_command
from roboeden_runtime.hosting.session import exclusive, read_session

NAME = {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,47}$"}
SOURCE_LIMIT = 32_768
AUTHORING = frozenset({"skill_reference", "save_online_skill"})
LIVE = "run_online_skill"
OBSERVE = "observe_current"
INTERNAL = "execute_online_source"


def tool(name, description, properties=None, required=()):
    return Tool(
        name=name,
        description=description,
        inputSchema={
            "type": "object",
            "properties": properties or {},
            "required": list(required),
            "additionalProperties": False,
        },
    )


REFERENCE = tool(
    "skill_reference",
    "List seed skill/library references (omit path), or read a numbered source excerpt.",
    {
        "path": {"type": "string"},
        "start_line": {"type": "integer", "minimum": 1},
    },
)
SAVE = tool(
    "save_online_skill",
    "Save the current Python implementation of a run-local skill without executing it. "
    "Define run(controller, request) and return a Stage 3 status dict. Returns the saved revision.",
    {
        "name": NAME,
        "source": {"type": "string", "minLength": 1, "maxLength": SOURCE_LIMIT},
    },
    ("name", "source"),
)
RUN = tool(
    LIVE,
    "Submit source and run it in one call, or omit source to reuse the latest run-local skill. An optional revision pins an existing version. "
    "Choose manipulation for contact/task motion (standard automatic return applies), "
    "or active_perception only for observation motion. Use JSON task parameters in arguments.",
    {
        "name": NAME,
        "source": {"type": "string", "minLength": 1, "maxLength": SOURCE_LIMIT},
        "revision": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "category": {"type": "string", "enum": ["manipulation", "active_perception"]},
        "arguments": {"type": "object"},
    },
    ("name", "category", "arguments"),
)
CUSTOM = (REFERENCE, SAVE, RUN)


def public_seed_tools(tools):
    return [
        entry
        for entry in tools
        if not entry.name.startswith("human_help_") and entry.name != INTERNAL
    ]


async def expected_tool_names():
    from action_skills.server import create_server

    tools = public_seed_tools(await create_server(lambda: None).list_tools())
    return [
        *(entry.name for entry in tools),
        OBSERVE,
        *(entry.name for entry in CUSTOM),
    ]


def reference_paths(workspace):
    result = {}
    for root in ("library_mcp", "action_tools", "examples"):
        for path in sorted((workspace / root).rglob("*")):
            relative = path.relative_to(workspace)
            if (
                path.is_file()
                and path.suffix in {".py", ".toml", ".md"}
                and "__pycache__" not in relative.parts
                and path.resolve().is_relative_to(workspace)
            ):
                result[relative.as_posix()] = path
    return result


def text(value):
    return [TextContent(type="text", text=json.dumps(value, ensure_ascii=False))]


def validate_source(source, skill, motion):
    # Parse only; never import or execute a submitted module in the gateway.
    tree = ast.parse(source, filename=f"{skill}.py")
    compile(tree, f"{skill}.py", "exec")
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if len(entries) != 1 or len(entries[0].args.posonlyargs + entries[0].args.args) != 2 or any(
        v is None for v in entries[0].args.kw_defaults
    ):
        raise ValueError("Expected def run(controller, request) with two positional arguments")
    # Restrict the check to explicit .motion_planning receivers and their simple aliases.
    aliases = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and isinstance(n.value, ast.Attribute) and n.value.attr == "motion_planning"
               for t in n.targets if isinstance(t, ast.Name)}
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        fn = call.func
        if fn.attr not in motion or not ((isinstance(fn.value, ast.Name) and fn.value.id in aliases)
                or (isinstance(fn.value, ast.Attribute) and fn.value.attr == "motion_planning")):
            continue
        spec = motion[fn.attr]
        for kw in call.keywords:
            if kw.arg and kw.arg not in spec["keywords"]:
                raise ValueError(f"Line {call.lineno}: unknown keyword {kw.arg!r}; use {fn.attr}{spec['signature']}")


def compact_views(reply):
    # Larger serialized replies can reach the planner as truncated JSON text instead of images.
    # Preserve native MCP blocks, both full fields of view, order, labels and the original evidence.
    from PIL import Image
    images = [c for c in reply.content if isinstance(c, ImageContent)]
    if not images or sum(len(c.data) for c in images) <= 560_000:
        return reply
    budget = 560_000 // len(images)
    blocks = []
    for c in reply.content:
        if not isinstance(c, ImageContent) or len(c.data) <= budget:
            blocks.append(c)
            continue
        with Image.open(BytesIO(base64.b64decode(c.data))) as im:
            rgb = im.convert("RGB")
        while True:
            for quality in (88, 74, 58):
                buf = BytesIO()
                rgb.save(buf, "JPEG", quality=quality)
                data = base64.b64encode(buf.getvalue()).decode("ascii")
                if len(data) <= budget:
                    break
            else:
                rgb.thumbnail((max(1, rgb.width*3//4), max(1, rgb.height*3//4)))
                continue
            break
        blocks.append(c.model_copy(update={"data": data, "mimeType": "image/jpeg"}))
    return reply.model_copy(update={"content": blocks})


def create_gateway(worker, workspace, archive, gate, worker_tools):
    from jsonschema import ValidationError, validate

    seed = public_seed_tools(worker_tools)
    names = {entry.name for entry in seed}
    if OBSERVE not in names or INTERNAL not in {entry.name for entry in worker_tools}:
        raise RuntimeError("The isolated worker does not expose the online runtime")
    schemas = {entry.name: entry.inputSchema for entry in [*seed, *CUSTOM]}
    references = reference_paths(workspace)
    motion = json.loads((workspace / "task_planner/motion_api.json").read_text())
    latest = {}
    lock = asyncio.Lock()
    server = Server("roboeden-skills")

    @server.list_tools()
    async def list_tools():
        return [*seed, *CUSTOM]

    @server.call_tool(validate_input=False)
    async def call(name, arguments):
        async with lock:
            if name not in schemas:
                raise ValueError("Tool is not available in this baseline")
            try:
                validate(arguments, schemas[name])
            except ValidationError as exc:
                field = ".".join(map(str, exc.absolute_path)) or "arguments"
                raise ValueError(f"{field}: {exc.message[:240]}") from None
            if name == REFERENCE.name:
                path = arguments.get("path")
                if path is None:
                    return text({"motion_api": "motion_api", "paths": list(references)})
                if path == "motion_api":
                    return text({k: v["signature"] for k, v in motion.items()})
                if path not in references:
                    raise ValueError("Reference path is not available")
                start = arguments.get("start_line", 1)
                lines = references[path].read_text(encoding="utf-8").splitlines()
                stop = min(len(lines), start + 179)
                return text(
                    {
                        "path": path,
                        "total_lines": len(lines),
                        "next_line": stop + 1 if stop < len(lines) else None,
                        "excerpt": "\n".join(
                            f"{i + 1}: {lines[i]}" for i in range(start - 1, stop)
                        ),
                    }
                )
            if name == LIVE and "source" in arguments and "revision" in arguments:
                raise ValueError("Pass source for a new revision OR revision for an existing skill")
            if name == SAVE.name or (name == LIVE and "source" in arguments):
                skill, source = arguments["name"], arguments["source"]
                data = source.encode("utf-8")
                if len(data) > SOURCE_LIMIT:
                    raise ValueError("Skill exceeds the UTF-8 source limit")
                validate_source(source, skill, motion)
                revision = hashlib.sha256(data).hexdigest()
                path = archive / f"{skill}-{revision}.py"
                if not path.exists():
                    with path.open("xb") as output:
                        output.write(data)
                latest[skill] = revision
                if name == SAVE.name:
                    return text({"name": skill, "revision": revision, "status": "saved_not_executed"})
            if name == LIVE:
                skill = arguments["name"]
                revision = arguments.get("revision", latest.get(skill))
                if not revision or latest.get(skill) != revision:
                    raise ValueError(
                        "Run the latest saved revision from this connection"
                    )
                path = archive / f"{skill}-{revision}.py"
                source = path.read_bytes()
                if hashlib.sha256(source).hexdigest() != revision:
                    raise RuntimeError("Saved source no longer matches its revision")
                admit(gate, f"{LIVE}:{skill}@{revision}")
                return compact_views(await worker.call_tool(
                    INTERNAL, {**arguments, "revision": revision, "source": source.decode("utf-8")}
                ))
            admit(gate, name)
            return compact_views(await worker.call_tool(name, arguments))

    return server


async def serve(data, workspace, gate, archive, control):
    # Keep generated code and its standard output/logs out of the gate and source archive.
    output = control / "online-runtime"
    output.mkdir(exist_ok=True)
    command = isolated_worker_command(
        data["repository"],
        data["ipc_directory"],
        output,
        token=data["bridge_token"],
        inference_token=data["inference_token"],
        agent_config=data["agent_config"],
        agent_generated=workspace,
        log_directory=data["log_directory"],
    )
    # Admission is owned by this trusted process, not the code executing in the worker.
    if "ROBOEDEN_ACTION_GATE" in os.environ:
        raise RuntimeError("Online gateway cannot inherit a worker-side action gate")
    arguments = StdioServerParameters(command=command[0], args=command[1:])
    async with (
        stdio_client(arguments) as (worker_in, worker_out),
        ClientSession(worker_in, worker_out) as worker,
    ):
        await worker.initialize()
        tools = (await worker.list_tools()).tools
        server = create_gateway(worker, workspace, archive, gate, tools)
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    args = parser.parse_args()
    data = read_session(args.session_file)
    workspace = Path(data["agent_generated"]).resolve(strict=True)
    if (
        workspace != Path(__file__).resolve().parent.parent
        or workspace.parent != args.session_file.resolve().parent
    ):
        raise ValueError("Use the gateway from the same run as the host")
    control = Path(data["control_output"])
    gate = Path(data["action_gate"])
    if gate.parent != control:
        raise ValueError("Expected an external Stage 4 action gate")
    archive = workspace.parent / "task" / "skills"
    with exclusive(
        control / ".controller.lock", "This robot session already has an MCP controller"
    ):
        archive.mkdir(mode=0o700, exist_ok=True)
        asyncio.run(serve(data, workspace, gate, archive, control))


if __name__ == "__main__":
    main()
