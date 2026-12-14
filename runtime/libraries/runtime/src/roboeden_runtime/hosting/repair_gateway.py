"""Single-controller Stage 4 gateway: run-local revisions, trials, and receipt handoff."""

import argparse
import ast
import asyncio
import hashlib
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import tomllib
from jsonschema import Draft202012Validator, validate
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from .._io import atomic_json
from ..action_gate import admit
from ..experiment_trace import recording, write_evaluation_handoff
from .isolation import isolated_worker_command
from .repair_agent import RepairAgent
from .repair_protocol import (
    INTERNAL,
    OBSERVE,
    REPAIR,
    REQUEST_SCHEMA,
    RUN_REPAIRED,
    RUN_SCHEMA,
    SOURCE_LIMIT,
)
from .session import exclusive, read_session

AUTHORIZE = Tool(
    name=REPAIR,
    inputSchema=REQUEST_SCHEMA,
    description=(
        "Hand off one observable blocked effect to the online skill repair agent. "
        "Use after two unsuccessful attempts at one skill or a clear capability gap. "
        "Wait for the real last trial receipt (ordinary tool status and camera images). "
        "Trial changes to the world persist; do not repeat a completed effect."
    ),
)
RUN = Tool(
    name=RUN_REPAIRED,
    inputSchema=RUN_SCHEMA,
    description=(
        "Call a newly created and validated run-local skill using the argument schema in its repair handoff."
    ),
)


@dataclass(frozen=True)
class Candidate:
    name: str
    revision: str
    mode: str
    schema: dict
    description: str


def feedback(value, *, error=False):
    return CallToolResult(
        isError=error,
        content=[TextContent(type="text", text=json.dumps(value, ensure_ascii=False))],
    )


def physical_status(result):
    if result.isError or not result.content or result.content[0].type != "text":
        return None
    try:
        return json.loads(result.content[0].text).get("status")
    except (ValueError, AttributeError):
        return None


def check_source(source):
    data = source.encode("utf-8")
    if len(data) > SOURCE_LIMIT:
        raise ValueError("Candidate exceeds the UTF-8 byte limit")
    tree = ast.parse(source)
    entries = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    if len(entries) != 1 or [arg.arg for arg in entries[0].args.args] != [
        "controller",
        "request",
    ]:
        raise ValueError("Define one run(controller, request) function")
    # Defense in depth for cooperative revisions; the process boundary is the existing bwrap worker.
    denied_imports = {
        "os",
        "sys",
        "subprocess",
        "socket",
        "pathlib",
        "importlib",
        "ctypes",
        "shutil",
        "multiprocessing",
        "builtins",
        "roboeden_runtime",
        "roboeden_sapien",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = {item.name.split(".")[0] for item in node.names}
        elif isinstance(node, ast.ImportFrom):
            imports = {(node.module or "").split(".")[0]}
        else:
            imports = set()
        if imports & denied_imports:
            raise ValueError(
                "Candidate must use the skill APIs, not direct system or simulator APIs"
            )
        if isinstance(node, ast.Name) and node.id in {
            "exec",
            "eval",
            "open",
            "compile",
            "__import__",
            "getattr",
            "setattr",
            "delattr",
            "globals",
            "vars",
        }:
            raise ValueError("Candidate may not use dynamic execution or direct I/O")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__")
            or node.attr
            in {
                "automatic_return_policy",
                "skill_config",
                "client",
                "_client",
                "_read_observation",
                "_automatic_return",
                "bridge",
                "_bridge",
                "_outcome_unknown",
                "_executions",
                "_execution_receipt",
            }
        ):
            raise ValueError("Candidate may not access protected controller internals")
    compile(tree, "<candidate>", "exec")
    return data


class Gateway:
    def __init__(
        self, run, data, worker, tools, agent, handoff=write_evaluation_handoff
    ):
        self.run, self.worker, self.agent = run, worker, agent
        self.gate = Path(data["action_gate"])
        self.logs = Path(data["log_directory"])
        self.workspace = Path(data["agent_generated"])
        self.directory = run / "repair"
        self.handoff = handoff
        self.lock = asyncio.Lock()
        self.stock = {
            t.name: t
            for t in tools
            if t.name not in {INTERNAL, OBSERVE}
            and not t.name.startswith("human_help_")
        }
        self.history = self.logs / "actions.jsonl"
        if not {INTERNAL, OBSERVE}.issubset({t.name for t in tools}):
            raise RuntimeError("Isolated worker is missing repair endpoints")
        if {REPAIR, RUN_REPAIRED} & self.stock.keys():
            raise ValueError(
                "Product registration conflicts with Stage 4 coordination tools"
            )
        self.catalog = list(self.stock.values())
        self.references = {
            p.relative_to(self.workspace).as_posix(): p
            for base in ("library_mcp", "action_tools", "examples")
            for p in (self.workspace / base).rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and p.suffix in {".py", ".toml", ".md"}
            and "__pycache__" not in p.parts
            and p.resolve().is_relative_to(self.workspace)
        }
        self.attempts, self.last_escalation = {}, {}
        self.promoted = {}
        self.poisoned = False
        self.preflight = None

    def event(self, **data):
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as out:
            out.write(
                json.dumps(
                    {"timestamp": datetime.now(timezone.utc).isoformat(), **data},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def check_stop(self):
        if (self.run / "STOP").exists():
            raise RuntimeError("external_stop")
        if self.poisoned:
            raise RuntimeError(
                "Execution outcome unknown; no further calls are authorized"
            )

    async def start_agent(self):
        # Start alongside the planner, but the review turn is strictly read-only.
        phase = "agent_start"
        try:
            await self.agent.start()
            self.event(event="agent_started")
            phase = "catalog_review"
            await self.agent.review(self.catalog, self.check_stop)
        except Exception as error:
            self.event(
                event="preflight_failed", phase=phase, reason=type(error).__name__
            )
            raise
        self.event(event="preflight_complete")

    async def motion(
        self, name, arguments, *, label=None, request_id=None, timeout=150
    ):
        self.check_stop()
        index = admit(self.gate, label or name)
        offset = self.history.stat().st_size if self.history.is_file() else 0
        if request_id:
            self.event(
                event="repair_action_admitted",
                request_id=request_id,
                index=index,
                tool=label or name,
            )
        try:
            # Once admitted, preserve unknown outcome rather than replay a timed-out action.
            result = await asyncio.wait_for(
                self.worker.call_tool(name, arguments), timeout=timeout
            )
        except BaseException:
            self.poisoned = True
            self.event(
                event="execution_outcome_unknown",
                request_id=request_id,
                index=index,
                tool=label or name,
            )
            raise
        receipt_event = self._finished_event(offset)
        action_id = receipt_event.get("action_id") if receipt_event else None
        if action_id and "result_file" in receipt_event:
            detail = self._read_detail(receipt_event)
            if detail.get("command_outcome_unknown"):
                self.poisoned = True
                self.event(
                    event="execution_outcome_unknown",
                    request_id=request_id,
                    index=index,
                    tool=label or name,
                )
        self.event(
            event="execution_receipt",
            request_id=request_id,
            index=index,
            tool=label or name,
            action_id=action_id,
            status=physical_status(result),
            is_error=bool(result.isError),
        )
        if request_id:
            path = self.directory / request_id / f"action-{index}.json"
            atomic_json(path, result.model_dump(mode="json", by_alias=True))
            self.event(
                event="repair_action_receipt",
                request_id=request_id,
                index=index,
                status=physical_status(result),
                receipt=path.relative_to(self.run).as_posix(),
            )
        return result, index

    def _finished_event(self, offset):
        if self.history.is_file():
            with self.history.open("rb") as history:
                history.seek(offset)
                lines = history.readlines()
            for line in reversed(lines):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "finished":
                    return event
        return None

    def _read_detail(self, event):
        action_id = event.get("action_id", "")
        if (
            len(action_id) == 32
            and all(c in "0123456789abcdef" for c in action_id)
            and event.get("result_file") == action_id + "/result.json"
        ):
            path = self.logs / action_id / "result.json"
            if path.resolve().is_relative_to(self.logs.resolve()) and path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        return {}

    async def candidate_call(self, entry, arguments, **kwargs):
        validate(arguments, entry.schema)
        path = self.directory / "revisions" / f"{entry.name}-{entry.revision}.py"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry.revision:
            raise RuntimeError("Candidate content has changed")
        return await self.motion(
            INTERNAL,
            {
                "name": entry.name,
                "revision": entry.revision,
                "mode": entry.mode,
                "source": data.decode("utf-8"),
                "arguments": arguments,
            },
            **kwargs,
        )

    async def stock_call(self, name, arguments, *, request_id=None):
        if name not in self.stock:
            raise ValueError("Unknown or unavailable stock skill")
        validate(arguments, self.stock[name].inputSchema)
        active = self.promoted.get(name)
        if active:
            result, index = await self.candidate_call(
                active,
                arguments,
                label=f"{name}@{active.revision}",
                request_id=request_id,
            )
        else:
            result, index = await self.motion(name, arguments, request_id=request_id)
        self.attempts[name] = self.attempts.get(name, 0) + 1
        return result, index

    def inspect(self, arguments):
        name, relative = arguments.get("skill"), arguments.get("path")
        if name is not None:
            if relative is not None or name not in self.stock:
                raise ValueError("Select one registered stock tool")
            tool = self.stock[name]
            return feedback(
                {
                    "name": name,
                    "description": tool.description,
                    "argument_schema": tool.inputSchema,
                }
            )
        if relative is None:
            return feedback(
                {"skills": sorted(self.stock), "paths": sorted(self.references)}
            )
        if relative not in self.references:
            raise ValueError("Only listed snapshot files are available")
        lines = self.references[relative].read_text(encoding="utf-8").splitlines()
        start = arguments.get("start_line", 1) - 1
        stop = min(start + 140, len(lines))
        return feedback(
            {
                "path": relative,
                "total_lines": len(lines),
                "next_line": stop + 1 if stop < len(lines) else None,
                "excerpt": "\n".join(
                    f"{i + 1}: {lines[i]}" for i in range(start, stop)
                )[:14000],
            }
        )

    def read_logs(self, arguments):
        path = self.history
        if not path.exists():
            return feedback({"entries": []})
        entries = []
        for line in reversed(path.read_text(encoding="utf-8").splitlines()):
            try:
                event = json.loads(line)
            except ValueError:
                continue  # A worker may still be appending its last line.
            if not arguments.get("skill") or event.get("action") == arguments["skill"]:
                entries.append(event)
        offset = arguments.get("offset", 0)
        limit = 4 if arguments.get("detail") else 12
        page = []
        for event in entries[offset : offset + limit]:
            row = {
                k: event[k]
                for k in (
                    "timestamp",
                    "action_id",
                    "action",
                    "event",
                    "status",
                    "request",
                    "reason",
                )
                if k in event
            }
            if arguments.get("detail"):
                record = self._read_detail(event)
                if record:
                    row["diagnostic"] = {
                        k: record.get(k)
                        for k in (
                            "status",
                            "reason",
                            "phase",
                            "planning",
                            "return_boundary",
                            "action_steps",
                            "command_outcome_unknown",
                            "planner_feedback",
                        )
                    }
                    if len(json.dumps(row["diagnostic"].get("planning"))) > 4600:
                        row["diagnostic"].pop("planning")
            page.append(row)
        return feedback(
            {
                "entries": page,
                "next_offset": offset + limit
                if len(entries) > offset + limit
                else None,
            }
        )

    def save(self, arguments, request):
        name = arguments["name"]
        if name in {
            REPAIR,
            RUN_REPAIRED,
            INTERNAL,
            OBSERVE,
            "observe_current",
        } or name.startswith("human_help_"):
            raise ValueError("Reserved skill name")
        existing = self.stock.get(name)
        requested = request.get("skill")
        if requested is not None and name != requested:
            raise ValueError(
                "Repair only the named skill; report a genuine capability gap separately"
            )
        if existing:
            if "argument_schema" in arguments or "description" in arguments:
                raise ValueError(
                    "A replacement keeps the stock description and argument schema"
                )
            schema, description = existing.inputSchema, existing.description or name
        else:
            schema, description = (
                arguments.get("argument_schema"),
                arguments.get("description"),
            )
            if (
                not isinstance(schema, dict)
                or not description
                or schema.get("type") != "object"
            ):
                raise ValueError(
                    "A new skill needs a description and object argument_schema"
                )
            schema_bytes = json.dumps(schema).encode()
            if (
                len(schema_bytes) > 8000
                or '"$ref"' in schema_bytes.decode()
                or '"$dynamicRef"' in schema_bytes.decode()
            ):
                raise ValueError(
                    "Use an inline JSON schema of at most 8000 bytes, without references"
                )
            Draft202012Validator.check_schema(schema)
        data = check_source(arguments["source"])
        revision = hashlib.sha256(data).hexdigest()
        candidate = Candidate(
            name, revision, "replace" if existing else "new", schema, description
        )
        directory = self.directory / "revisions"
        path = directory / f"{name}-{revision}.py"
        if not path.exists():
            with path.open("xb") as out:
                out.write(data)
        atomic_json(directory / f"{name}-{revision}.json", vars(candidate))
        return candidate

    async def repair(self, request):
        self.check_stop()
        requested = request.get("skill")
        if request["kind"] == "repeated_failure":
            if requested not in self.stock:
                raise ValueError("Name the existing skill that failed")
            if (
                self.attempts.get(requested, 0) - self.last_escalation.get(requested, 0)
                < 2
            ):
                raise ValueError(
                    "Try the named skill at least twice before escalating or re-escalating"
                )
        elif requested is not None:
            raise ValueError("Omit skill for a capability gap")
        if self.preflight is None:
            raise RuntimeError("Online repair did not start")
        try:
            await asyncio.shield(self.preflight)
        except Exception as error:
            reason = type(error).__name__
            self.event(
                event="request_blocked",
                kind=request["kind"],
                skill=requested,
                phase="preflight",
                reason=reason,
            )
            raise RuntimeError(
                f"Online skill repair preflight failed ({reason}); "
                "the request was not dispatched and no repair actions ran."
            ) from error
        self.check_stop()
        request_id = uuid.uuid4().hex
        folder = self.directory / request_id
        folder.mkdir()
        atomic_json(folder / "request.json", request)
        reference = self.handoff(
            self.run, "planner", "skill-repair", json.dumps(request, ensure_ascii=False)
        )
        if requested:
            self.last_escalation[requested] = self.attempts[requested]
        self.event(
            event="request",
            request_id=request_id,
            reference=str(reference),
            kind=request["kind"],
            skill=requested,
        )

        latest, last, last_candidate, last_index, last_tool = {}, None, None, None, None
        calls = 0

        async def dispatch(name, arguments):
            nonlocal last, last_index, last_candidate, last_tool, calls
            self.check_stop()
            if name == "inspect_skills":
                return self.inspect(arguments)
            if name == "read_skill_logs":
                return self.read_logs(arguments)
            if name == "save_candidate":
                entry = self.save(arguments, request)
                latest[entry.name] = entry
                return feedback(
                    {
                        "name": entry.name,
                        "revision": entry.revision,
                        "status": "saved_not_tested",
                    }
                )
            if calls >= 8:
                raise ValueError(
                    "This repair request has reached its eight-action trial limit"
                )
            calls += 1
            entry = None
            if name == "observe_current":
                result, index = await self.motion(
                    OBSERVE, {}, label="repair_observe", request_id=request_id
                )
            elif name == "call_existing_skill":
                result, index = await self.stock_call(
                    arguments["name"], arguments["arguments"], request_id=request_id
                )
            elif name == "test_candidate":
                entry = latest.get(arguments["name"])
                if entry is None or entry.revision != arguments["revision"]:
                    raise ValueError(
                        "Test an exact revision saved in this repair request"
                    )
                result, index = await self.candidate_call(
                    entry,
                    arguments["arguments"],
                    label=f"repair_trial:{entry.name}@{entry.revision}",
                    request_id=request_id,
                )
            else:
                raise ValueError("Unknown repair tool")
            last, last_candidate, last_index, last_tool = result, entry, index, name
            return result

        context = dict(request)
        if requested:
            context["skill_contract"] = self.stock[requested].inputSchema
        try:
            answer = await self.agent.turn(
                "Repair request "
                + request_id
                + ":\n"
                + json.dumps(context, ensure_ascii=False)
                + "\nHandoff reference: "
                + str(reference),
                check_stop=self.check_stop,
                dispatch=dispatch,
            )
        except (RuntimeError, OSError, ValueError, TimeoutError) as error:
            answer = {
                "status": "blocked",
                "summary": f"Repair turn ended: {type(error).__name__}.",
            }

        validated = (
            answer["status"] == "validated"
            and last is not None
            and physical_status(last) == "completed"
            and last_tool != "observe_current"
            and any(item.type == "image" for item in last.content)
            and not self.poisoned
            and not (self.run / "STOP").exists()
        )
        entry = last_candidate if validated else None
        handoff = {
            "status": "validated" if validated else "blocked",
            "summary": answer["summary"],
            "request_id": request_id,
            "action_index": last_index,
            "outcome_unknown": self.poisoned,
        }
        if last_index is not None:
            handoff["receipt"] = (
                (folder / f"action-{last_index}.json").relative_to(self.run).as_posix()
            )
        if entry:
            handoff["published"] = {
                "name": entry.name,
                "revision": entry.revision,
                "mode": entry.mode,
                "description": entry.description,
                "argument_schema": entry.schema,
            }
        reference = self.handoff(
            self.run, "skill-repair", "planner", json.dumps(handoff, ensure_ascii=False)
        )
        handoff["handoff_reference"] = str(reference)
        atomic_json(folder / "result.json", handoff)
        if entry:
            self.promoted[entry.name] = entry
        self.event(event="handoff", **handoff)
        # Keep the status and image blocks verbatim in their original order.
        note = TextContent(
            type="text",
            text=json.dumps({"repair_handoff": handoff}, ensure_ascii=False),
        )
        if last is None:
            return CallToolResult(content=[note], isError=True)
        return last.model_copy(update={"content": [*last.content, note]})

    def server(self):
        server = Server("roboeden-skills")

        @server.list_tools()
        async def list_tools():
            return [*self.catalog, AUTHORIZE, RUN]

        @server.call_tool()
        async def call(name, arguments):
            async with self.lock:
                if name == REPAIR:
                    return await self.repair(arguments)
                if name == RUN_REPAIRED:
                    revision = self.promoted.get(arguments["name"])
                    if revision is None or revision.mode != "new":
                        raise ValueError("No validated new skill by that name")
                    result, _ = await self.candidate_call(
                        revision,
                        arguments["arguments"],
                        label=f"{revision.name}@{revision.revision}",
                    )
                    return result
                result, _ = await self.stock_call(name, arguments)
                return result

        return server


async def serve(run, data, directory, settings):
    with (directory / "worker-stderr.log").open("a") as diagnostics:
        await _serve(run, data, directory, settings, diagnostics)


async def _serve(run, data, directory, settings, diagnostics):
    output = directory / "worker"
    output.mkdir()
    command = isolated_worker_command(
        data["repository"],
        data["ipc_directory"],
        output,
        token=data["bridge_token"],
        inference_token=data["inference_token"],
        inference_socket=data.get("inference_socket"),
        agent_config=data["agent_config"],
        agent_generated=data["agent_generated"],
        log_directory=data["log_directory"],
        online_repair=True,
        provider_key_env=settings.get("provider", {}).get("api_key_env"),
    )
    agent = RepairAgent(directory, settings)
    async with (
        stdio_client(StdioServerParameters(command=command[0], args=command[1:]), errlog=diagnostics) as (
            rx,
            tx,
        ),
        ClientSession(rx, tx) as worker,
    ):
        await worker.initialize()
        gateway = Gateway(run, data, worker, (await worker.list_tools()).tools, agent)
        server = gateway.server()
        gateway.preflight = asyncio.create_task(gateway.start_agent())
        try:
            async with stdio_server() as (reader, writer):
                await server.run(reader, writer, server.create_initialization_options())
        finally:
            if not gateway.preflight.done():
                gateway.preflight.cancel()
            await asyncio.gather(gateway.preflight, return_exceptions=True)
            await agent.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, required=True)
    args = parser.parse_args()
    session = args.session_file.resolve(strict=True)
    run = session.parent
    data = read_session(session)
    control = run / "host/control"
    gate = control / "action_gate.json"
    host = json.loads((run / "host/host.json").read_text())
    if (
        run.parent.name != "evaluation"
        or host["task_control"].get("online_skill_repair") != 1
        or Path(data["agent_generated"]) != run / "agent_generated"
        or Path(data["control_output"]) != control
        or Path(data["action_gate"]) != gate
    ):
        raise ValueError("Expected a repair-enabled Stage 4 session from this run")
    sys.path.insert(
        0, str(run)
    )  # Resolve the same run-local planner in the repair process.
    settings = tomllib.loads(
        Path(os.environ["ROBOEDEN_REPAIR_PLANNER_SETTINGS"]).read_text()
    )
    directory = run / "repair"
    with exclusive(
        control / ".controller.lock", "This robot session already has an MCP controller"
    ):
        directory.mkdir(mode=0o700)
        (directory / "revisions").mkdir()
        with recording(run, directory / "codex-home", "skill-repair") as record:
            asyncio.run(serve(run, data, directory, settings))
            record["exit_code"] = 0


if __name__ == "__main__":
    main()
