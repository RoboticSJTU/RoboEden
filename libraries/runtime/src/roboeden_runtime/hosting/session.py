"""Private host connection descriptor and single-controller ownership."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

from ..process import identity


def default_session_file():
    selected = os.environ.get("ROBOEDEN_SKILLS_SESSION_FILE")
    if selected:
        return Path(selected)
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    return state / "roboeden/skills-session.json"


@contextmanager
def file_lock(path, message, *, shared=False, wait=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        os.chmod(path, 0o600)
        try:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(stream, mode if wait else mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(message) from None
        yield


def exclusive(path, message):
    return file_lock(path, message)


def write_private(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(data, stream)
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def read_session(path):
    path = Path(path)
    if not path.exists():
        raise RuntimeError("No robot host session. Start roboeden-skills-host first.")
    data = json.loads(path.read_text())
    if (
        data.get("schema_version") != 1
        or identity(data["owner"]["pid"]) != data["owner"]
    ):
        raise RuntimeError("Robot host is no longer running; start a new host session.")
    return data
