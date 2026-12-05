"""Append-only, process-local timing spans. No model or simulator dependencies."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import threading
import time
import uuid

from ._io import canonical


class TimingRecorder:
    """Record inclusive monotonic spans, using one file per writer.

    A start without an end is incomplete, not zero-duration. Worker metadata
    contains only data available to that worker.
    """

    def __init__(self, path, *, clock=time.perf_counter_ns):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.clock_id = uuid.uuid4().hex
        self._parent = ContextVar("timing_parent_" + self.clock_id, default=None)
        self._lock = threading.Lock()

    def _write(self, event):
        data = canonical(dict(schema_version=1, clock_id=self.clock_id, pid=os.getpid(), **event)) + b"\n"
        with self._lock, self.path.open("ab") as stream:
            stream.write(data)
            stream.flush()

    @contextmanager
    def span(self, stage, *, source="live", batch_size=None, inner_calls=None, sim_clock=None, metadata=None):
        if not isinstance(stage, str) or not stage:
            raise ValueError("stage must be nonempty")
        if source not in ("live", "module_cache"):
            raise ValueError("Invalid timing source")
        for value in (batch_size, inner_calls):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Counts must be nonnegative integers or null")
        metadata = {} if metadata is None else metadata
        canonical(metadata)
        span_id = uuid.uuid4().hex
        before = None if sim_clock is None else float(sim_clock())
        self._write(
            dict(
                event="start",
                span_id=span_id,
                parent_id=self._parent.get(),
                stage=stage,
                source=source,
                batch_size=batch_size,
                inner_calls=inner_calls,
                metadata=metadata,
                ns=self.clock(),
            )
        )
        token = self._parent.set(span_id)
        status = "completed"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            self._parent.reset(token)
            sim_seconds = None if before is None else float(sim_clock()) - before
            self._write(
                dict(event="end", span_id=span_id, ns=self.clock(), status=status, sim_seconds=sim_seconds)
            )

    def call(self, stage, function, *args, timing=None, **kwargs):
        """timing is span metadata; all other kwargs go to function unchanged."""
        with self.span(stage, **(timing or {})):
            return function(*args, **kwargs)
