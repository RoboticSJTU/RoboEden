"""Cached robot observation/execution plus an optional simulated-human callback."""

import time

import numpy as np
from robot_interface import JointPositionCommand


class RobotSession:
    def __init__(self, bridge, *, initial_observation, on_step=None, assistance=None, stop_requested=None, recording_only_steps=False):
        self._recording_only_steps = recording_only_steps
        self._stop_requested = stop_requested
        self._bridge = bridge
        self._observation = initial_observation
        self._on_step = on_step
        self._assistance = dict(assistance or {})

    def request_assistance(self, name):
        """Invoke an explicitly installed application capability, never a robot motion."""
        if self._stop_requested is not None and self._stop_requested():
            raise RuntimeError("external_stop")
        if name not in self._assistance:
            raise RuntimeError("human_assistance_unavailable")
        receipt=self._assistance[name]()
        self._observation=receipt['observation']
        return receipt

    def get_observation(self):
        """Return the last complete Observation, including all cameras, without reading the bridge."""
        if self._observation is None:
            raise RuntimeError("Final observation unavailable; recover the session before continuing")
        return self._observation

    def execute_trajectory(self, positions, *, stop_requested=None):
        """Execute all precomputed commands; update the cache from each step's result.

        Rows contain arm positions followed by normalized gripper opening.
        Validation happens before execution. The loop only dispatches and records;
        backend errors or episode termination end execution without retries or replanning.
        """
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or not len(positions) or not np.isfinite(positions).all():
            raise ValueError("Expected a nonempty finite command matrix")
        if positions.shape[1] != len(self.get_observation().robot_state.joint_names) + 1:
            raise ValueError("Command columns must match observed arm joints plus gripper")
        commands = [JointPositionCommand(row) for row in positions]
        receipt = dict(
            completed_steps=0,
            total_steps=len(commands),
            command_outcome_unknown=False,
            status="completed",
            truncated=False,
            recording_errors=[],
        )
        recording_only = (self._recording_only_steps and
                          getattr(self._bridge, "supports_recording_steps", False))
        backend_seconds = 0.0
        try:
            for command in commands:
                if ((stop_requested is not None and stop_requested()) or
                        (self._stop_requested is not None and self._stop_requested())):
                    receipt.update(status="interrupted", cancelled=True)
                    break
                began = time.monotonic()
                try:
                    result = (self._bridge.step_recording(command) if recording_only
                              else self._bridge.step(command))
                except Exception as error:
                    receipt.update(
                        status="interrupted", command_outcome_unknown=True, error_type=type(error).__name__
                    )
                    break
                finally:
                    backend_seconds += time.monotonic() - began
                if not recording_only:
                    self._observation = result.observation
                receipt["completed_steps"] += 1
                receipt["truncated"] = bool(result.truncated or result.terminated)
                if self._on_step is not None:
                    try:
                        self._on_step(result.frame if recording_only else self._observation)
                    except Exception as error:
                        receipt["recording_errors"].append(type(error).__name__)
                if receipt["truncated"]:
                    if receipt["completed_steps"] < receipt["total_steps"]:
                        receipt["status"] = "interrupted"
                    break
        finally:
            if recording_only:
                # Also refresh after cancellation/errors; never publish RGB-only
                # frames or the pre-trajectory observation as the final state.
                self._observation = None
                self._observation = self._bridge.get_observation()
        return dict(receipt, backend_step_seconds=backend_seconds, observation=self._observation)
