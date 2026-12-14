"""Claim a trusted relay invocation before exec, closing the launch/persist crash window."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import write_atomic


def plan(folder, command, log):
    folder.mkdir(parents=True, exist_ok=True)
    write_atomic(
        folder / "plan.json", {"command": command, "output": str(log.resolve())}
    )
    return folder


def spawn(folder, cwd, env):
    with Path(json.loads((folder / "plan.json").read_text())["output"]).open(
        "ab"
    ) as log:
        return subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "roboeden.stages.skill_learning.supervisor.relay",
                str(folder),
            ],
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


def claim(folder):
    argv = json.loads((folder / "plan.json").read_text())["command"]
    # Publish a complete exclusive receipt: a competing helper never execs a second Lead.
    mine = folder / ("owner-" + str(os.getpid()) + ".tmp")
    write_atomic(
        mine,
        dict(pid=os.getpid(), ticks=process_identity(os.getpid()), epoch=time.time()),
    )
    try:
        os.link(mine, folder / "owner.json")
    except FileExistsError:
        return
    finally:
        mine.unlink()
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    claim(Path(sys.argv[1]))
