"""JSON-RPC transport for one local Codex app-server process."""

from collections import deque
import json
import queue
import subprocess
import threading
import time


class AppServer:
    def __init__(self, command, *, environment, cwd, stderr):
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            bufsize=1,
        )
        self.messages = queue.Queue()
        self.pending = deque()
        self.sequence = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.messages.put(json.loads(line))
        except (OSError, ValueError) as error:
            self.messages.put(dict(transport_error=str(error)))
        finally:
            self.messages.put(dict(transport_error="Codex app-server exited"))

    def send(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def receive(self, timeout):
        if self.pending:
            return self.pending.popleft()
        try:
            message = self.messages.get(timeout=max(0, timeout))
        except queue.Empty as error:
            raise TimeoutError("Planner wall-clock budget exhausted") from error
        if "transport_error" in message:
            raise RuntimeError(message["transport_error"])
        return message

    def request(self, method, params, timeout=60):
        self.sequence += 1
        identifier = self.sequence
        self.send(dict(id=identifier, method=method, params=params))
        waiting = []
        deadline = time.monotonic() + timeout
        try:
            while True:
                message = self.receive(deadline - time.monotonic())
                if message.get("id") == identifier and "method" not in message:
                    if "error" in message:
                        raise RuntimeError(f"{method}: {message['error']}")
                    return message["result"]
                waiting.append(message)
        finally:
            self.pending.extendleft(reversed(waiting))

    def reject(self, message):
        self.send(
            dict(id=message["id"], error=dict(code=-32601, message="Only robot action tools are available"))
        )

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
            except OSError:
                self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
