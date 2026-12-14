"""Host-owned action history and per-call execution records."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid
import numpy as np


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


class ActionLog:
    def __init__(self, root, action, request):
        self.root, self.action, self.request = Path(root), action, request
        self.id = uuid.uuid4().hex
        self.directory = self.root / self.id
        self.errors = []
        self.started_at = self.timestamp()
        self.ready = self.write(lambda: self.directory.mkdir(parents=True, exist_ok=True))
        self.history("started", request=request)

    @staticmethod
    def timestamp():
        return datetime.now(timezone.utc).isoformat()

    def write(self, operation):
        """Logging errors must not change an action's execution outcome."""
        try:
            operation()
            return True
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            self.errors.append(message)
            print(f"Action log {self.id}: {message}", file=sys.stderr)
            return False

    def append(self, path, record):
        def save():
            with path.open("a") as stream:
                stream.write(json.dumps(record, default=json_default, ensure_ascii=False) + "\n")

        self.write(save)

    def history(self, event, **values):
        self.append(
            self.root / "actions.jsonl",
            dict(timestamp=self.timestamp(), action_id=self.id, action=self.action, event=event, **values),
        )

    def phase(self, name):
        self.append(self.directory / "events.jsonl", dict(timestamp=self.timestamp(), phase=name))

    def record(self, name, value):
        self.write(
            lambda: (self.directory / f"{name}.json").write_text(
                json.dumps(value, default=json_default, ensure_ascii=False, indent=2) + "\n"
            )
        )

    def trajectory(self, commands, phases, final_joints, final_eef, control_dt):
        self.write(
            lambda: np.savez_compressed(
                self.directory / "trajectory.npz",
                commands=commands,
                final_joints=final_joints,
                final_eef=final_eef,
            )
        )
        self.write(
            lambda: (self.directory / "trajectory.json").write_text(
                json.dumps(dict(phases=phases, control_dt=control_dt)) + "\n"
            )
        )

    def finish(self, record):
        record = dict(
            record,
            action_id=self.id,
            action=self.action,
            request=self.request,
            started_at=self.started_at,
            finished_at=self.timestamp(),
            logging_errors=self.errors,
        )
        self.record("result", record)
        self.history(
            "finished",
            status=record["planner_feedback"]["status"],
            reason=record["planner_feedback"].get("reason"),
            action_status=record["status"],
            result_file=f"{self.id}/result.json",
        )
