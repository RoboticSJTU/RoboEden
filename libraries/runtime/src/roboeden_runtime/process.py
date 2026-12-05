"""Host ownership and cooperative cancellation."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import threading
import time

from ._io import atomic_json


class RunCancelled(BaseException):
    """Cooperative SIGINT/SIGTERM cancellation, distinct from a host execution error."""


def identity(pid=None):
    """PID plus Linux start ticks prevents signalling a reused PID."""
    pid = os.getpid() if pid is None else pid
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rfind(")") + 2 :].split()
        if fields[0] == "Z":
            return None
        return {"pid": pid, "start_ticks": fields[19]}
    except (OSError, IndexError):
        return None


@contextmanager
def run_lock(output):
    """Prevent concurrent hosts from writing the same output directory."""
    with (Path(output) / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Output already has an active supervisor") from error
        yield


@contextmanager
def cancellation_signals():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def cancel(signum, frame):
        raise RunCancelled(signal.Signals(signum).name)

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def host_lifecycle(output):
    """Lock the host output and record its lifecycle, including cancellation.

    Nest bridge, video and gateway contexts inside this context so resources
    close before the final lifecycle record.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output), cancellation_signals():
        started = time.monotonic()
        record = dict(status="running", owner=identity(), started_unix=time.time())
        atomic_json(output / "lifecycle.json", record)
        try:
            yield
        except RunCancelled as error:
            record.update(
                status="cancelled", exit_reason="received_signal", signal=str(error), signal_sender="unknown"
            )
            raise
        except BaseException as error:
            record.update(status="failed", exit_reason=type(error).__name__)
            raise
        else:
            record.update(status="completed", exit_reason="normal_return")
        finally:
            record.update(ended_unix=time.time(), wall_seconds=time.monotonic() - started)
            atomic_json(output / "lifecycle.json", record)
