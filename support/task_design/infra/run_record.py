"""Persist a uniquely named start/end receipt even for failed scene invocations."""

from contextlib import contextmanager
import json
from pathlib import Path
import time
from uuid import uuid4

from .transcript import utc_now


def save(path, fields):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(fields, indent=2, ensure_ascii=False))
    tmp.replace(path)


@contextmanager
def invocation(folder, **fields):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid4().hex + ".json")
    start = time.monotonic()
    row = dict(**fields, started_utc=utc_now(), status="running")
    save(path, row)
    try:
        yield row
    except BaseException as exc:
        row.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        row.update(ended_utc=utc_now(), elapsed_seconds=round(time.monotonic()-start, 6))
        save(path, row)
