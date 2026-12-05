"""Write supervisor acknowledgments without following a sandbox-controlled mailbox symlink."""

import json
import os
from uuid import uuid4


def acknowledge(run, name, value):
    if not name.endswith(".json") or "/" in name:
        raise ValueError("Invalid mailbox filename")
    folder = run / "supervisor-inbox"
    folder.mkdir(exist_ok=True)
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    tmp = uuid4().hex + ".tmp"
    try:
        with os.fdopen(
            os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd), "w"
        ) as out:
            json.dump(value, out, ensure_ascii=False)
        os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
