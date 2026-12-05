"""Keep one traced isolated Lead on its assignment, including explicit L5 rework."""

import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
from uuid import UUID


def recovery_command(command, directory):
    inbox = directory / "supervisor-inbox"
    if any(
        (inbox / key).exists()
        for key in ("pause-stop.json", "task-paused.json", "recovery-stop.json")
    ):
        return None
    path = inbox / "l5-review.json"
    if (
        not path.exists()
        or len(command) < 3
        or Path(command[0]).name != "codex"
        or command[1] != "exec"
    ):
        return None
    notice = json.loads(path.read_text())
    issue = notice.get("rework") or {}
    if notice.get("status") not in {
        "rework_required",
        "acceptance_rejected",
    } or not issue.get("review_id"):
        return None
    # Only resume the unique top-level exec rollout in this isolated run, never a relay or delegate.
    home = directory / ".codex"
    roots = []
    for rollout in (home / "sessions").glob("*/*/*/rollout-*.jsonl"):
        with rollout.open() as f:
            meta = json.loads(f.readline())["payload"]
        if (
            meta.get("source") == "exec"
            and not meta.get("parent_thread_id")
            and Path(meta.get("cwd", "")).resolve() == directory.resolve()
        ):
            roots.append(str(UUID(meta["id"])))
    if len(roots) != 1:
        return None
    tid = roots[0]
    prefix = command[: command.index("--")] if "--" in command else None
    if prefix is None:
        return None
    if prefix[2:3] == ["resume"]:
        if prefix[-1] != tid:
            return None
    else:
        prefix = [*prefix[:2], "resume", *prefix[2:], tid]
    marker = (
        directory
        / "development-reviews"
        / (
            "resumed-"
            + hashlib.sha256(issue["review_id"].encode()).hexdigest()
            + ".json"
        )
    )
    marker.parent.mkdir(exist_ok=True)
    try:
        with marker.open("x") as f:
            json.dump({"review": issue["review_id"], "thread": tid}, f)
    except FileExistsError:
        return None
    return [
        *prefix,
        "--",
        "Continue your existing assignment. Read supervisor-inbox/l5-review.json. Follow the rework finding, inspect original evidence and the last verified state before any physical action. Do not repeat an unknown motion or resubmit unchanged evidence. Do not end merely because an L5 review failed. Honor pauses and budgets.",
    ]


def main(command):
    directory = Path.cwd()
    paused = directory / "supervisor-inbox/pause-stop.json"
    restart = directory / "supervisor-inbox/recovery-stop.json"
    if paused.exists() or restart.exists():
        return 0
    proc = subprocess.Popen(command)
    stopping = False

    def forward(sig, _):
        nonlocal stopping
        stopping = True
        if proc.poll() is None:
            proc.send_signal(sig)

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, forward)
    while True:
        try:
            status = proc.wait(timeout=1)
            if status or stopping:
                return status
            retry = recovery_command(command, directory)
            if (
                not retry
                or paused.exists()
                or (directory / "supervisor-inbox/task-paused.json").exists()
            ):
                return status
            proc = subprocess.Popen(retry)
        except subprocess.TimeoutExpired:
            if paused.exists() or restart.exists():
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
