"""Recording-only execution contracts; native rendering is measured separately."""
from types import SimpleNamespace

import numpy as np
import pytest

from robot_interface import (Observation, RGBDImage, RobotState, RobotInfo, RGBFrame,
                             RecordingFrame, RecordingStep, SimulatorBridge, OutputConfig)
from roboeden_runtime.process import RunCancelled
from roboeden_runtime.robot_session import RobotSession


def observation(step):
    return Observation([RGBDImage('wrist', np.full((3, 4, 3), step, np.uint8),
                                 np.full((3, 4), step + 1, np.float32))],
                       RobotState(('joint',), np.array([step * .01]), np.zeros(1),
                                  np.zeros(2), 1.), step, step * .05, np.eye(4), 'base')


class Backend:
    robot_info = RobotInfo(('joint',), np.array([[-1, 1]]), .05)

    def __init__(self, *, fail_at=None, cancel=False, truncate_at=None, read_error=False):
        self.index = 0
        self.reads = 0
        self.fail_at, self.cancel = fail_at, cancel
        self.truncate_at, self.read_error = truncate_at, read_error

    def step_recording(self, command):
        if self.index == self.fail_at:
            if self.cancel:
                raise RunCancelled('test external stop')
            raise OSError('test backend failure')
        self.index += 1
        frame = RecordingFrame([RGBFrame('wrist', observation(self.index).images[0].rgb)],
                               self.index, self.index * .05)
        return RecordingStep(frame, truncated=self.index == self.truncate_at)

    def get_observation(self):
        self.reads += 1
        if self.read_error:
            raise OSError('test final capture failure')
        return observation(self.index)


def session(backend, on_step=None, **kwargs):
    bridge = SimulatorBridge(backend)
    return RobotSession(bridge, initial_observation=observation(0), on_step=on_step,
                        recording_only_steps=True, **kwargs), bridge


def test_recording_steps_refresh_once_and_preserve_frames():
    backend = Backend()
    frames = []
    host, bridge = session(backend, frames.append)
    result = host.execute_trajectory([[0., 1.]] * 4)
    assert result['completed_steps'] == 4 and result['status'] == 'completed'
    assert backend.reads == 1 and bridge.observation_revision == 4
    assert [f.step_index for f in frames] == [1, 2, 3, 4]
    assert all(not hasattr(f.images[0], 'depth') for f in frames)
    assert host.get_observation().step_index == 4
    assert np.all(host.get_observation().images[0].depth == 5)


@pytest.mark.parametrize('kind', ['stop', 'failure', 'cancel', 'truncated'])
def test_interruption_has_current_complete_observation(kind):
    backend = Backend(fail_at=2 if kind in ('failure', 'cancel') else None,
                      cancel=kind == 'cancel', truncate_at=2 if kind == 'truncated' else None)
    host, _ = session(backend, stop_requested=lambda: kind == 'stop' and backend.index == 2)
    if kind == 'cancel':
        with pytest.raises(RunCancelled):
            host.execute_trajectory([[0., 1.]] * 5)
    else:
        result = host.execute_trajectory([[0., 1.]] * 5)
        assert result['status'] == 'interrupted' and result['completed_steps'] == 2
        assert result['command_outcome_unknown'] == (kind == 'failure')
    assert backend.reads == 1 and host.get_observation().step_index == 2
    assert np.all(host.get_observation().images[0].depth == 3)


def test_recording_error_does_not_stop_commands():
    backend = Backend()
    def fail(frame):
        raise OSError('test encoder failure')
    host, _ = session(backend, fail)
    result = host.execute_trajectory([[0., 1.]] * 3)
    assert result['status'] == 'completed' and len(result['recording_errors']) == 3
    assert host.get_observation().step_index == 3


def test_refresh_failure_never_publishes_old_observation():
    backend = Backend(read_error=True)
    host, _ = session(backend)
    with pytest.raises(OSError):
        host.execute_trajectory([[0., 1.]])
    with pytest.raises(RuntimeError, match='observation unavailable'):
        host.get_observation()
    with pytest.raises(RuntimeError, match='observation unavailable'):
        host.execute_trajectory([[0., 1.]])
    assert backend.index == 1


def test_dense_recording_disables_rgb_only_capability(tmp_path):
    bridge = SimulatorBridge(Backend(), OutputConfig(enabled=True, directory=str(tmp_path)))
    assert not bridge.supports_recording_steps
    with pytest.raises(RuntimeError, match='unavailable'):
        bridge.step_recording(None)
    assert bridge.observation_revision == 0


def test_non_supporting_backend_keeps_normal_step():
    from robot_interface import StepResult
    state = SimpleNamespace(index=0)
    def step(command):
        state.index += 1
        return StepResult(observation(state.index), 0., False, False, False)
    host = RobotSession(SimpleNamespace(step=step), initial_observation=observation(0),
                        recording_only_steps=True)
    assert host.execute_trajectory([[0., 1.]])['status'] == 'completed'
    assert host.get_observation().step_index == 1
