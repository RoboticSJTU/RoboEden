"""Run one autonomous task in one persistent Codex thread."""

import argparse
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import tomllib
from urllib.parse import urlsplit

from roboeden_runtime.codex_runtime import executable, planner_models

from .transport import AppServer
from .online_gateway import AUTHORING, expected_tool_names

SERVER = "roboeden-skills"
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "view_image",
    "apps",
    "plugins",
    "multi_agent",
    "goals",
    "sleep_tool",
    "image_generation",
    "browser_use",
    "computer_use",
    "code_mode",
    "code_mode_only",
    "code_mode_host",
    "recommended_plugins",
    "artifact",
    "default_mode_request_user_input",
)
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["completed", "stopped"]},
        "reason": {"type": "string"},
    },
    "required": ["status", "reason"],
    "additionalProperties": False,
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_prompt():
    """Include skill experience without granting the planner filesystem access."""
    directory = Path(__file__).parent
    base = (directory / "prompt.md").read_text(encoding="utf-8").strip()
    experience = (directory / "experience.md").read_text(encoding="utf-8").strip()
    return base + ("\n\n" + experience if experience else "") + "\n"


def provider_configuration(settings):
    """Optional Responses provider; persist only endpoint and key environment name."""
    provider = settings.get("provider")
    if provider is None:
        return {}
    if not isinstance(provider, dict) or set(provider) != {"base_url", "api_key_env"}:
        raise ValueError("Provider requires exactly base_url and api_key_env; never put credentials in TOML")
    url = provider["base_url"]
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Invalid provider URL")
    env = provider["api_key_env"]
    if not isinstance(env, str) or not env.isidentifier():
        raise ValueError("Provider key must be an environment variable name")
    return {"model_provider": "campaign_responses",
            "model_providers.campaign_responses.name": "Campaign Responses",
            "model_providers.campaign_responses.base_url": url.rstrip("/"),
            "model_providers.campaign_responses.env_key": env,
            "model_providers.campaign_responses.wire_api": "responses",
            "model_providers.campaign_responses.requires_openai_auth": False}


def codex_configuration(settings, session_file, python):
    """Use an explicit robot-tool allowlist and no inherited developer integrations."""
    tools = asyncio.run(expected_tool_names())
    if not tools:
        raise RuntimeError("No action skills are registered")
    config = {
        "model": settings["model"],
        "model_reasoning_effort": settings["reasoning_effort"],
        "web_search": "disabled",
        "project_doc_max_bytes": 0,
        "skills.include_instructions": False,
        "include_apps_instructions": False,
        "include_environment_context": False,
        "include_collaboration_mode_instructions": False,
        f"mcp_servers.{SERVER}.command": python,
        f"mcp_servers.{SERVER}.args": [
            "-B",
            str(Path(__file__).with_name("online_gateway.py")),
            "--session-file",
            str(session_file),
        ],
        f"mcp_servers.{SERVER}.enabled_tools": list(tools),
        f"mcp_servers.{SERVER}.startup_timeout_sec": 60,
        f"mcp_servers.{SERVER}.tool_timeout_sec": settings["max_wall_seconds"],
    }
    config.update(provider_configuration(settings))
    # The host authorizes only these explicitly allowlisted simulation actions.
    config.update({f"mcp_servers.{SERVER}.tools.{tool}.approval_mode": "approve" for tool in tools})
    config.update({f"features.{feature}": False for feature in DISABLED_FEATURES})
    return config


def command_for(config):
    """Start Codex; attach MCP only at thread/start to share one robot connection."""
    from roboeden_runtime.provider import flags
    command = [str(executable()), *flags()]
    for name, value in config.items():
        if name.startswith("mcp_servers."):
            continue
        command.extend(["-c", f"{name}={json.dumps(value)}"])
    return command + ["app-server", "--stdio"]


def apply_assistance_policy(config, prompt, *, allow_assistance):
    """Restrict both supplied and generated tool configurations for physical trials."""
    if type(allow_assistance) is not bool:
        raise ValueError("allow_assistance must be a boolean")
    config = dict(config)
    if not allow_assistance:
        key = f"mcp_servers.{SERVER}.enabled_tools"
        excluded = {name for name in config[key] if name.startswith("human_help_")}
        config[key] = [name for name in config[key] if name not in excluded]
        for name in excluded:
            config.pop(f"mcp_servers.{SERVER}.tools.{name}.approval_mode", None)
        prompt += ("\n\nThis run is physical-only: simulated human assistance is disabled. "
                   "This overrides any general assistance guidance above. Use observation or "
                   "physical skills; stop with evidence if these cannot achieve the current operator. "
                   "Do not request or substitute simulated object relocation.")
    return config, prompt


def model_catalog(settings, output):
    """Keep the selected model's capabilities, with sequential direct tool calls."""
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    if "provider" not in settings:
        models = planner_models(home)
    else:
        # Bundled metadata needs no login, remote refresh, or endpoint capability guess.
        bundled = subprocess.run(["codex", "debug", "models", "--bundled"], check=True, capture_output=True, text=True, timeout=15)
        models = json.loads(bundled.stdout)["models"]
    model = next((item for item in models if item["slug"] == settings["model"]), None)
    if model is None:
        raise ValueError(
            f"Selected model is absent from the local Codex catalog: {settings['model']}"
        )
    model.update(
        supports_parallel_tool_calls=False,
        experimental_supported_tools=[],
        tool_mode="none" if "provider" in settings else "direct",
        apply_patch_tool_type=None,
        multi_agent_version=None,
        multi_agent_reasoning_effort=None,
        supports_search_tool=False,
    )
    path = output / "model-catalog.json"
    write_json(path, dict(models=[model]))
    return path


def task_environment(output):
    """Keep Codex task history isolated; reference the existing login without copying it."""
    original_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).resolve()
    home = output / "codex-home"
    home.mkdir(mode=0o700)
    authentication = original_home / "auth.json"
    if os.getenv("ROBOEDEN_PROVIDER_MODE") != "api" and authentication.is_file():
        (home / "auth.json").symlink_to(authentication)
    environment = dict(os.environ, CODEX_HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
    return environment


def initial_input(host, instruction, output):
    """Read the current host cache once; only RGB enters the model input."""
    from roboeden_robot import Robot
    from roboeden_runtime.configuration import load_runtime_configuration
    from roboeden_runtime.hosting.session import read_session
    from roboeden_runtime.observation import (
        RobotSessionClient,
        configured_camera_observation,
        png_bytes,
    )

    if not instruction.strip():
        raise ValueError("Task instruction must not be empty")
    descriptor = read_session(Path(host["session_file"]))
    runtime = load_runtime_configuration(descriptor["agent_config"])
    camera_names = set(
        Robot.load_parameters(
            runtime.robot_configs, runtime.robot_id, camera_config=runtime.camera_config
        )["cameras"]
    )
    client = RobotSessionClient(
        Path(descriptor["ipc_directory"]) / "bridge.sock", descriptor["bridge_token"]
    )
    raw_observation = client.get_observation()
    observation = configured_camera_observation(raw_observation, camera_names)
    directory = output / "initial"
    directory.mkdir()
    from urllib.parse import quote
    available = ", ".join(camera.name for camera in observation.images)
    content = [dict(type="text", text=instruction + "\nAvailable camera IDs: " + available + ". Use these exact IDs in skill arguments.")]
    record = {}
    for index, camera in enumerate(observation.images):
        destination = directory / ("camera-" + quote(camera.name, safe="") + ".png")
        destination.write_bytes(png_bytes(camera.rgb))
        record[camera.name] = str(destination)
        content.extend(
            [
                dict(type="text", text=f"Camera: {camera.name}"),
                dict(type="localImage", path=str(destination)),
            ]
        )
    write_json(
        output / "input.json",
        dict(
            instruction=instruction,
            images=record,
            step_index=observation.step_index,
            observation_id=observation.extras["observation_id"],
            excluded_cameras=[
                camera.name for camera in raw_observation.images if camera.name not in camera_names
            ],
        ),
    )
    return content


def check_discovery(response, expected_tools):
    servers = response.get("data", [])
    active = [server for server in servers if server.get("tools")]
    if len(active) != 1 or active[0].get("name") != SERVER:
        raise RuntimeError("Expected only the robot skills MCP server")
    if active[0].get("runtimeStatus") != "connected" or active[0].get("toolsError"):
        raise RuntimeError(f"Robot MCP is not connected: {active[0].get('runtimeStatus')}")
    tools = active[0]["tools"]
    names = set(tools) if isinstance(tools, dict) else {tool["name"] for tool in tools}
    if names != set(expected_tools):
        raise RuntimeError(f"Unexpected action tools: {sorted(names)}")


def save_images(value, directory):
    """Store MCP image blocks once and keep transcript JSON compact."""
    if isinstance(value, list):
        return [
            save_images(item, directory)
            for item in value
            if not (isinstance(item, dict) and item.get("type") == "reasoning")
        ]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "image" and isinstance(value.get("data"), str):
        data = base64.b64decode(value["data"])
        extension = ".png" if value.get("mimeType") == "image/png" else ".jpg"
        path = directory / (hashlib.sha256(data).hexdigest()[:20] + extension)
        path.write_bytes(data)
        return {**{key: item for key, item in value.items() if key != "data"}, "path": str(path)}
    return {key: save_images(item, directory) for key, item in value.items()}


def run_task(server, *, host, instruction, output, settings, prompt, mcp_config=None,
             operator_contract=None, whole_task_benchmark=False):
    if operator_contract is not None:
        from .operator_contract import validate_contract, operator_instruction, OPERATOR_PROMPT
        if whole_task_benchmark:
            raise ValueError("Operator development and whole-task benchmark are mutually exclusive")
        operator_contract = validate_contract(operator_contract)
        instruction = operator_instruction(operator_contract)
        prompt += "\n\n" + OPERATOR_PROMPT
        write_json(output / "operator_contract.json", operator_contract)
    elif not whole_task_benchmark:
        raise ValueError("Supply current operator_contract; whole-task execution requires explicit benchmark mode")
    start = time.monotonic()
    images = output / "images"
    images.mkdir()
    control=host.get("task_control",{})
    net_limit = int(os.environ.get("ROBOEDEN_NET_THINKING_LIMIT", "0"))
    supervised = whole_task_benchmark and bool(control.get("stop_file")) and net_limit > 0
    # The supervisor owns the whole-task deadline. Action/RPC timeouts remain bounded.
    deadline = float("inf") if supervised else start + settings["max_wall_seconds"]
    content = initial_input(host, instruction, output)
    initialized = server.request(
        "initialize",
        dict(
            clientInfo=dict(name="roboeden_task_planner", version="1.0"),
            capabilities=dict(experimentalApi=True),
        ),
    )
    server.send(dict(method="initialized"))
    if mcp_config is None:
        config = codex_configuration(settings, Path(host["session_file"]), sys.executable)
        mcp_config = {key: value for key, value in config.items() if key.startswith("mcp_servers.")}
    mcp_config, prompt = apply_assistance_policy(
        mcp_config, prompt, allow_assistance=settings.get("allow_assistance", operator_contract is None))
    tools = set(mcp_config[f"mcp_servers.{SERVER}.enabled_tools"])
    thread = server.request(
        "thread/start",
        dict(
            cwd=str(output),
            ephemeral=False,
            environments=[],
            baseInstructions=prompt,
            developerInstructions="Use only the provided online skill and robot tools. Do not request human input.",
            approvalPolicy="never",
            sandbox="read-only",
            model=settings["model"],
            config=mcp_config,
        ),
    )
    thread_id = thread["thread"]["id"]
    metadata = dict(
        thread_id=thread_id,
        host_session_file=host["session_file"],
        model=settings["model"],
        reasoning_effort=settings["reasoning_effort"],
        codex=initialized.get("userAgent"),
    )
    if supervised:
        metadata["supervised_net_thinking_limit_seconds"] = net_limit
    write_json(output / "session.json", metadata)
    discovery = server.request("mcpServerStatus/list", dict(threadId=thread_id, serverName=SERVER))
    write_json(output / "tools.json", discovery)
    check_discovery(discovery, tools)
    turn = server.request(
        "turn/start",
        dict(
            threadId=thread_id,
            input=content,
            environments=[],
            effort=settings["reasoning_effort"],
            outputSchema=FINAL_SCHEMA,
        ),
    )
    turn_id = turn["turn"]["id"]
    metadata["turn_id"] = turn_id
    write_json(output / "session.json", metadata)
    actions, active, final_text = [], {}, ""
    try:
        with (output / "events.jsonl").open("w") as log:
            while True:
                now = time.monotonic()
                if control.get("stop_file") and Path(control["stop_file"]).exists():
                    raise RuntimeError("external_stop")
                # A submitted action has its own bounded finish window, even at the task deadline.
                wait_until = (
                    min(started for started, robot in active.values() if robot) + settings["max_wall_seconds"]
                    if any(robot for _, robot in active.values()) else deadline
                )
                if now >= wait_until:
                    raise TimeoutError(
                        "Action completion timed out"
                        if active
                        else "Planner wall-clock budget exhausted"
                    )
                try:
                    message = server.receive(min(wait_until-now, .5) if control else wait_until-now)
                except TimeoutError:
                    if control:continue
                    raise
                method = message.get("method", "")
                params = message.get("params", {})
                if "id" in message and method:
                    server.reject(message)
                    raise RuntimeError(f"Planner requested unavailable interaction: {method}")
                if params.get("threadId") != thread_id:
                    continue
                # Keep action evidence and final text, not hidden reasoning or token streams.
                if method in ("item/started", "item/completed", "turn/completed", "error"):
                    item = params.get("item", {})
                    if item.get("type") == "reasoning":
                        continue
                    record = save_images(
                        dict(elapsed_seconds=time.monotonic() - start, **message), images
                    )
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    if item.get("type") == "mcpToolCall":
                        if item["server"] != SERVER or item["tool"] not in tools:
                            raise RuntimeError("Planner called an unlisted action")
                        if method == "item/started":
                            if active:
                                raise RuntimeError(
                                    "Planner submitted multiple actions without waiting"
                                )
                            robot = item["tool"] not in AUTHORING
                            active[item["id"]] = (time.monotonic(), robot)
                            print(f"{'Action' if robot else 'Authoring'}: {item['tool']}", flush=True)
                        elif method == "item/completed":
                            began, robot = active.pop(item["id"], (time.monotonic(), item["tool"] not in AUTHORING))
                            if not robot:
                                continue
                            action = dict(
                                record["params"]["item"], wall_seconds=time.monotonic() - began
                            )
                            actions.append(action)
                            write_json(output / "actions.json", actions)
                    elif item.get("type") == "agentMessage" and method == "item/completed":
                        final_text = item["text"]
                    if method == "turn/completed":
                        if params["turn"]["status"] != "completed":
                            raise RuntimeError(
                                f"Model turn ended: {params['turn'].get('error') or params['turn']['status']}"
                            )
                        conclusion = json.loads(final_text)
                        if conclusion.get("status") not in (
                            "completed",
                            "stopped",
                        ) or not isinstance(conclusion.get("reason"), str):
                            raise ValueError("Planner did not return a task conclusion")
                        if whole_task_benchmark and not active:
                            from .timeout_recovery import recoverable, MESSAGE
                            if recoverable(conclusion, actions, used=bool(metadata.get("recovery_turn")),
                                           stop_file=control.get("stop_file")) and time.monotonic() < deadline:
                                turn = server.request("turn/start", dict(threadId=thread_id,
                                    input=[dict(type="text", text=MESSAGE)], environments=[],
                                    effort=settings["reasoning_effort"], outputSchema=FINAL_SCHEMA))
                                turn_id = turn["turn"]["id"]
                                metadata["recovery_turn"] = dict(turn_id=turn_id, trigger=conclusion)
                                write_json(output / "session.json", metadata)
                                final_text = ""
                                continue
                        if operator_contract is not None:
                            conclusion["planner_status"] = conclusion["status"]
                            if conclusion["status"] == "completed":
                                conclusion["status"] = "awaiting_vlm_acceptance"
                            conclusion["advance_authorized"] = False
                            conclusion["execution_mode"] = "single_operator_development"
                        return dict(
                            conclusion,
                            **metadata,
                            wall_seconds=time.monotonic() - start,
                            action_count=len(actions),
                            outcome_source="planner",
                        )
    except (Exception, KeyboardInterrupt) as error:
        try:
            server.request("turn/interrupt", dict(threadId=thread_id, turnId=turn_id), timeout=10)
        except Exception:
            pass
        return dict(
            status="stopped",
            reason=str(error) or "Interrupted by host",
            **metadata,
            wall_seconds=time.monotonic() - start,
            action_count=len(actions),
            action_outcome_unknown=any(robot for _, robot in active.values()),
            outcome_source="host",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-info", type=Path, required=True)
    parser.add_argument("--instruction", help="Whole-task instruction; legacy benchmark only")
    parser.add_argument("--operator-contract", type=Path, help="Current development operator JSON")
    parser.add_argument("--whole-task-benchmark", action="store_true", help="Explicit legacy whole-task evaluation, not path development")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    args = parser.parse_args()
    host = None
    whole_task_benchmark = args.whole_task_benchmark
    if args.operator_contract:
        if args.instruction or args.whole_task_benchmark:
            parser.error("Operator development cannot include a whole-task instruction")
    else:
        if not args.instruction:
            parser.error("Supply --operator-contract or a whole-task --instruction")
        if not whole_task_benchmark:
            try:
                host = json.loads(args.host_info.read_text())
            except (OSError, ValueError) as error:
                parser.error(str(error))
            control = host.get("task_control", {})
            if not isinstance(control, dict) or not all(control.get(key) for key in ("output", "max_actions", "stop_file")):
                parser.error("Stage 3 requires --operator-contract or --whole-task-benchmark --instruction")
            whole_task_benchmark = True
    output = args.output.resolve()
    if output.exists():
        parser.error("Use a fresh planner output directory")
    if os.environ.get("ROBOEDEN_TRACED_PLANNER") != str(output):
        from roboeden_runtime.experiment_trace import recording
        run = args.host_info.resolve().parent.parent
        with recording(run, output / "codex-home", "planner") as receipt:
            receipt["exit_code"] = run_planner(args, output, host=host, whole_task_benchmark=whole_task_benchmark)
            return receipt["exit_code"]
    return run_planner(args, output, host=host, whole_task_benchmark=whole_task_benchmark)


def run_planner(args, output, *, host, whole_task_benchmark):
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    server, stderr = None, None
    try:
        settings = tomllib.loads(args.config.read_text())
        if os.getenv("ROBOEDEN_PUBLIC_MODEL"):
            settings.update(model=os.environ["ROBOEDEN_PUBLIC_MODEL"],reasoning_effort=os.environ["ROBOEDEN_PUBLIC_EFFORT"])
            if os.getenv("ROBOEDEN_PROVIDER_MODE")=="api":
                settings["provider"]={"base_url":os.environ["ROBOEDEN_PROVIDER_URL"],"api_key_env":os.environ["ROBOEDEN_PROVIDER_KEY_NAME"]}
        if settings["max_wall_seconds"] <= 0:
            raise ValueError("max_wall_seconds must be positive")
        if host is None:
            host = json.loads(args.host_info.read_text())
        control=host.get("task_control",{})
        if control.get("output") and output != Path(control["output"]).resolve():
            raise ValueError("Use the task output assigned by this host: "+control["output"])
        config = codex_configuration(settings, Path(host["session_file"]).resolve(), sys.executable)
        if "provider" not in settings and os.getenv("ROBOEDEN_PROVIDER_MODE") != "api":
            config["model_catalog_json"] = str(model_catalog(settings, output))
        if "provider" in settings and not os.environ.get(settings["provider"]["api_key_env"]):
            raise ValueError("Configured provider API key environment variable is unset")
        write_json(output / "configuration.json", dict(settings=settings, codex=config))
        prompt = load_prompt()
        instruction = args.instruction
        contract = None
        if args.operator_contract:
            from .operator_contract import validate_contract, operator_instruction, OPERATOR_PROMPT
            contract = validate_contract(json.loads(args.operator_contract.read_text()))
            instruction = operator_instruction(contract)
            write_json(output / "operator_contract.json", contract)
        (output / "prompt.md").write_text(prompt)
        environment = task_environment(output)
        stderr = (output / "app-server.log").open("w")
        server = AppServer(command_for(config), environment=environment, cwd=output, stderr=stderr)
        result = run_task(
            server,
            host=host,
            instruction=instruction,
            output=output,
            settings=settings,
            prompt=prompt,
            operator_contract=contract,
            whole_task_benchmark=whole_task_benchmark,
            mcp_config={
                key: value for key, value in config.items() if key.startswith("mcp_servers.")
            },
        )
    except (Exception, KeyboardInterrupt) as error:
        result = dict(
            status="stopped",
            reason=str(error) or "Interrupted by host",
            outcome_source="host",
            wall_seconds=time.monotonic() - started,
        )
    if args.operator_contract:
        from .operator_contract import operator_candidate_result
        result = operator_candidate_result(result)
    else:
        result["execution_mode"] = "whole_task_benchmark"
    # Preserve the task conclusion before closing any transport or log handle.
    write_json(output / "result.json", result)
    cleanup_errors = []
    for resource in (server, stderr):
        if resource is not None:
            try:
                resource.close()
            except Exception as error:
                cleanup_errors.append(str(error))
    if cleanup_errors:
        write_json(output / "cleanup.json", dict(errors=cleanup_errors))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
