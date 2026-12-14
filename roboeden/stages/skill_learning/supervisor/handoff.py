"""Build the same inspectable launcher handoff for initial dispatch and same-seat recovery."""

from pathlib import Path
import json
import shlex

from roboeden.services.prompts import render_prompt
from roboeden.stages.skill_learning.edge_io import write_atomic
from .contract import packet_ok

VERSION = 2


def prepare(folder, repo, run, config, packet, *, isolated=None):
    packet_ok(packet)
    folder.mkdir(parents=True, exist_ok=True)
    payload = folder / "lead-input.json"
    if isolated:
        payload = folder / "continuation.txt"
        payload.write_text(
            json.dumps(packet, ensure_ascii=False, indent=2)
            + "\n\n"
            + render_prompt("stage3/continuation.md.j2")
            + "\n",
            encoding="utf-8",
        )
    else:
        write_atomic(payload, packet)
    # The relay sees exactly what stdin will deliver. Task text never enters the shell command.
    command = [
        "python3",
        "roboeden/services/functions/desktop_start.py",
        "task_development",
        str(Path(run).relative_to(repo)),
        "--input",
        config["bundle"],
        "--agent-config",
        config["agent_config"],
    ]
    if isolated:
        command.extend(["--resume", isolated])
    invocation = (
        shlex.join(command) + " < " + shlex.quote(str(payload.relative_to(repo)))
    )
    return render_prompt(
        "stage3/trusted-root.md.j2",
        invocation=invocation,
        payload=payload.read_text(encoding="utf-8").rstrip("\n"),
    )
