"""Start the product planner from the same run-local sources as its host."""

import argparse
import json
import os
from pathlib import Path
import sys

from ..agent_workspace import WORKSPACE, require_local_package, validate_binding
from ..experiment_trace import run_recorded
from .session import read_session


def planner_command(workspace, host_info, arguments):
    workspace = Path(workspace).expanduser()
    if workspace.name != WORKSPACE or workspace.is_symlink():
        raise ValueError("Select the run's agent_generated directory")
    workspace = workspace.resolve(strict=True)
    if not (workspace / "task_planner/run.py").is_file():
        raise ValueError("The run's planner entry point is missing")
    host_info = Path(host_info).expanduser().resolve(strict=True)
    if host_info.parent.parent != workspace.parent:
        raise ValueError("Use host information from the same run as agent_generated")
    host = json.loads(host_info.read_text(encoding="utf-8"))
    if host["status"] != "ready":
        raise ValueError("Wait for this run's host to become ready")
    session_file = Path(host["session_file"]).resolve(strict=True)
    if session_file.parent != workspace.parent:
        raise ValueError("Host session must belong to the same run")
    session = read_session(session_file)
    if session.get("agent_generated") and Path(session["agent_generated"]).resolve(strict=True) != workspace:
        raise ValueError("Host is pinned to a different agent_generated workspace")
    config = Path(session["agent_config"]).resolve(strict=True)
    if not config.is_relative_to(workspace.parent):
        raise ValueError("Host configuration must belong to the same run")
    roots, _ = validate_binding(config, workspace)
    for name in ("action_skills", "roboeden_action_tools"):
        require_local_package(name, roots, workspace)
    inherited = os.environ.get("PYTHONPATH", "")
    pythonpath = os.pathsep.join([str(workspace.parent), *map(str, roots), *([inherited] if inherited else [])])
    environment = dict(os.environ, PYTHONPATH=pythonpath, PYTHONNOUSERSITE="1")
    control = host.get("task_control", {})
    entry = f"{workspace.name}.task_planner.run"
    if control.get("online_skill_repair") == 1:
        entry = "roboeden_runtime.hosting.repair_planner"
    elif control:
        entry = "roboeden_runtime.hosting.evaluation_planner"
    # Select the explicit whole-task mode. Older product CLIs otherwise
    # infer evaluation mode from a positive (now retired) action budget.
    if control.get("output") and control.get("stop_file") and "--instruction" in arguments and "--whole-task-benchmark" not in arguments:
        arguments = [*arguments, "--whole-task-benchmark"]
    command = [sys.executable, "-P", "-B", "-m", entry,
               "--host-info", str(host_info), *arguments]
    return command, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-generated", type=Path, required=True, help="This run's agent_generated copy")
    parser.add_argument("--host-info", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--instruction")
    mode.add_argument("--operator-contract", type=Path, help="Current Stage 3 operator JSON")
    parser.add_argument("--whole-task-benchmark", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.whole_task_benchmark and args.operator_contract:
        parser.error("--whole-task-benchmark requires --instruction")
    arguments = ["--output", str(args.output)]
    if args.operator_contract:
        arguments += ["--operator-contract", str(args.operator_contract)]
    else:
        arguments += ["--instruction", args.instruction]
    if args.whole_task_benchmark:
        arguments.append("--whole-task-benchmark")
    if args.config is not None:
        arguments += ["--config", str(args.config)]
    try:
        command, environment = planner_command(args.agent_generated, args.host_info, arguments)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    run = args.agent_generated.resolve().parent
    output = args.output.absolute()
    if not output.is_relative_to(run) or output == run or output.exists() or output != output.resolve():
        parser.error("Planner output must be a new subdirectory of this run")
    environment["ROBOEDEN_TRACED_PLANNER"] = str(output)
    raise SystemExit(run_recorded(command, run, output / "codex-home", "planner", environment))


if __name__ == "__main__":
    main()
