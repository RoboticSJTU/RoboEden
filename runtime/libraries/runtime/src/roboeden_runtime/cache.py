"""Content-addressed byte caches. Only public derived outputs belong in ModuleCache."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import uuid
from ._io import atomic_json, canonical


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value):
        raise ValueError("Invalid cache identifier")
    return value


class ModuleCache:
    """A partition-bound byte cache with content validation and per-key locks."""

    def __init__(self, directory, *, partition, module, signature, origin):
        identifier(partition)
        identifier(module)
        if not isinstance(signature, str) or not re.fullmatch("[a-f0-9]{64}", signature):
            raise ValueError("A SHA-256 implementation/dependency signature is required")
        if not isinstance(origin, str) or not origin:
            raise ValueError("A source run identity is required")
        self.directory = Path(directory) / partition / module
        self.partition, self.module, self.signature, self.origin = partition, module, signature, origin

    def key(self, inputs):
        if not isinstance(inputs, bytes):
            raise TypeError("Cache inputs must be serialized bytes with shape/dtype/units included")
        return hashlib.sha256(
            canonical(
                {
                    "partition": self.partition,
                    "module": self.module,
                    "signature": self.signature,
                    "input_sha256": hashlib.sha256(inputs).hexdigest(),
                }
            )
        ).hexdigest()

    @contextmanager
    def _locked(self, key):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def get_or_compute(self, inputs, compute, *, validate=None):
        """Return (bytes, receipt). A failing producer/validator is never cached."""
        key = self.key(inputs)
        meta = self.directory / (key + ".json")
        payload = self.directory / (key + ".bin")
        with self._locked(key):
            try:
                record = json.loads(meta.read_text())
                data = payload.read_bytes()
                if (
                    record["key"] == key
                    and record["signature"] == self.signature
                    and record["partition"] == self.partition
                    and hashlib.sha256(data).hexdigest() == record["output_sha256"]
                ):
                    if validate is not None:
                        validate(data)
                    return data, {**record, "mode": "cached"}
            except (OSError, ValueError, KeyError, TypeError):
                pass
            data = compute()
            if not isinstance(data, bytes):
                raise TypeError("Module producer must return bytes")
            if validate is not None:
                validate(data)
            record = {
                "schema_version": 1,
                "key": key,
                "module": self.module,
                "partition": self.partition,
                "signature": self.signature,
                "origin": self.origin,
                "input_sha256": hashlib.sha256(inputs).hexdigest(),
                "output_sha256": hashlib.sha256(data).hexdigest(),
            }
            temporary = self.directory / (key + "." + uuid.uuid4().hex + ".tmp")
            try:
                temporary.write_bytes(data)
                temporary.replace(payload)
                atomic_json(meta, record)
            finally:
                temporary.unlink(missing_ok=True)
            return data, {**record, "mode": "live"}
