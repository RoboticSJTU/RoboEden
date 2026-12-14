"""Codex stdio entry: connect one isolated skill process to an existing host."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys

from .isolation import isolated_worker_command
from .session import default_session_file, exclusive, read_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-file", type=Path, default=default_session_file())
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    try:
        data = read_session(args.session_file)
        output = Path(data["control_output"])
        with exclusive(
            output / ".controller.lock",
            "This robot session already has an MCP controller. Close it before connecting another.",
        ):
            if data.get("action_gate"):
                os.environ["ROBOEDEN_ACTION_GATE"] = data["action_gate"]
            else:
                os.environ.pop("ROBOEDEN_ACTION_GATE", None)
            command = isolated_worker_command(
                data["repository"],
                data["ipc_directory"],
                output,
                token=data["bridge_token"],
                inference_token=data["inference_token"],
                inference_socket=data.get("inference_socket"),
                agent_config=data["agent_config"],
                agent_generated=data.get("agent_generated"),
                log_directory=data.get("log_directory"),
            )
            if args.diagnostics:
                command.append("--diagnostics")
            # The parent retains the ownership lock; stdin/stdout remain MCP-only.
            child = subprocess.Popen(command, start_new_session=True)

            def forward(signum, frame):
                if child.poll() is None:
                    os.killpg(child.pid, signum)

            previous_handlers = {
                sig: signal.signal(sig, forward)
                for sig in (signal.SIGINT, signal.SIGTERM)
            }
            try:
                status = child.wait()
            finally:
                for sig, handler in previous_handlers.items():
                    signal.signal(sig, handler)
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            raise SystemExit(status if status >= 0 else 128 - status)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        print(f"roboeden-skills-mcp: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
