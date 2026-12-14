"""Optional wall-time summaries and recorder spans; CUDA synchronization is opt-in."""

from contextlib import contextmanager
from contextvars import ContextVar
import time

# Optional cooperative cancellation between native compute batches.
planning_check = ContextVar("planning_check", default=None)


class Timings:
    def __init__(self, recorder=None, *, enabled=False, synchronize_cuda=False):
        self.recorder = recorder
        self.enabled = enabled or recorder is not None
        self.synchronize_cuda = synchronize_cuda
        self.start = time.perf_counter()
        self.stages = {}

    def _sync(self):
        if self.synchronize_cuda:
            import torch

            if torch.cuda.is_initialized():
                torch.cuda.synchronize()

    @contextmanager
    def measure(
        self,
        name,
        *,
        kind="compute",
        sim_clock=None,
        source="live",
        batch_size=None,
        inner_calls=None,
        metadata=None,
    ):
        if check := planning_check.get():
            check()
        if not self.enabled:
            yield
            return
        from contextlib import nullcontext

        self._sync()
        start = time.perf_counter()
        context = (
            nullcontext()
            if self.recorder is None
            else self.recorder.span(
                name,
                source=source,
                sim_clock=sim_clock,
                batch_size=batch_size,
                inner_calls=inner_calls,
                metadata=metadata,
            )
        )
        try:
            with context:
                yield
        finally:
            self._sync()
            entry = self.stages.setdefault(name, dict(kind=kind, wall_seconds=0.0, calls=0))
            entry["wall_seconds"] += time.perf_counter() - start
            entry["calls"] += 1

    def call(self, name, function, *args, kind="compute", batch_size=None, **kwargs):
        with self.measure(name, kind=kind, batch_size=batch_size):
            return function(*args, **kwargs)

    def snapshot(self):
        return dict(total_wall_seconds=time.perf_counter() - self.start, stages=self.stages)
