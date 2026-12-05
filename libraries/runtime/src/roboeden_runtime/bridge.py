"""Authenticated session adapter, including an explicit simulation-only human action."""

import hmac
import os
from pathlib import Path
import socket
import uuid
from .wire import encode_message, receive_message, send_message


class ObservationBridgeHost:
    def __init__(self, session, socket_path, *, token, camera_names, project_observation,
                 trajectory_recorder=None):
        self.session, self.path, self.token = session, Path(socket_path), token
        self.trajectory_recorder = trajectory_recorder
        self.camera_names, self.project_observation = camera_names, project_observation
        self.episode = uuid.uuid4().hex
        self.applied_steps = 0
        self.truncated = False
        self.recovery_error = None
        self._cached_snapshot = None
        self._cached_wire = None
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self.listener.listen(4)
        self.listener.settimeout(0.2)

    def _snapshot(self):
        if self._cached_snapshot is None:
            payload = self.project_observation(self.session.get_observation(), self.camera_names)
            self._cached_snapshot = dict(
                ok=True,
                observation_id=f"{self.episode}:{self.applied_steps}",
                observation=payload,
                truncated=self.truncated,
            )
            self._cached_wire = encode_message(self._cached_snapshot)
        return self._cached_snapshot

    def handle(self, request):
        if (
            not isinstance(request, dict)
            or not isinstance(request.get("token"), str)
            or not hmac.compare_digest(request["token"], self.token)
        ):
            return dict(ok=False, error="unauthorized")
        operation = request.get("operation")
        fields = {"operation", "token"}
        if operation == "execute_trajectory":
            fields |= {"positions", "expected_observation_id"}
        if operation == "request_assistance":
            fields |= {"name", "expected_observation_id"}
        if operation not in ("get_observation", "execute_trajectory", "request_assistance") or set(request) != fields:
            return dict(ok=False, error="unsupported_operation_or_fields")
        if self.recovery_error:
            return dict(ok=False, error=self.recovery_error)
        if operation == "get_observation":
            return self._snapshot()
        if self._snapshot()["observation_id"] != request["expected_observation_id"]:
            return dict(ok=False, error="stale_observation_action_not_executed")
        if self.truncated:
            return dict(ok=False, error="episode_truncated")
        self._cached_snapshot = self._cached_wire = None
        if operation == "request_assistance":
            # Invalidate old plans even when the intervention fails after mutation.
            self.episode = uuid.uuid4().hex
            receipt = self.session.request_assistance(request["name"])
        else:
            receipt = None
            recording_errors = []
            try:
                if self.trajectory_recorder is not None:
                    try:
                        self.trajectory_recorder.begin(
                            self.session.get_observation(), request["expected_observation_id"])
                    except Exception as error:
                        recording_errors.append("recording_start:" + type(error).__name__)
                receipt = self.session.execute_trajectory(request["positions"])
            finally:
                if self.trajectory_recorder is not None:
                    try:
                        recording = self.trajectory_recorder.finish(receipt)
                        if receipt is not None and recording is not None:
                            receipt["recording"] = recording
                            recording_errors.extend(recording["errors"])
                    except Exception as error:
                        recording_errors.append("recording_finish:" + type(error).__name__)
                if receipt is not None:
                    receipt.setdefault("recording_errors", []).extend(recording_errors)
        receipt.pop("observation")
        self.applied_steps += receipt["completed_steps"]
        self.truncated = receipt["truncated"]
        snapshot = self._snapshot()
        return {**snapshot, "execution": receipt}

    def poll(self):
        try:
            connection, _ = self.listener.accept()
        except socket.timeout:
            return
        with connection:
            connection.settimeout(10)
            try:
                response = self.handle(receive_message(connection))
            except Exception as error:
                response = dict(ok=False, error="robot_session_failed:" + type(error).__name__)
            try:
                send_message(connection, self._cached_wire if response is self._cached_snapshot else response)
            except (BrokenPipeError, ConnectionResetError):
                # The action (if any) was already recorded. A cancelled caller
                # cannot turn a cooperative STOP into a host-wide failure.
                pass

    def close(self):
        self.listener.close()
        self.path.unlink(missing_ok=True)
