import json
import numpy as np
import pytest
from PIL import Image
from robot_interface import (SimulatorBridge, SimulatorBackend, OutputConfig,
                        JointPositionCommand, Observation, RGBDImage, RobotInfo,
                        RobotState, StepResult)


class FakeBackend(SimulatorBackend):
    @property
    def robot_info(self):
        return RobotInfo(('joint',), np.array([[-1., 1.]]), 0.05)

    def reset(self, seed=None):
        self.index = 0
        self.q = np.zeros(1)
        return self.get_observation()

    def get_observation(self):
        return Observation([RGBDImage('../camera',
            np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8),
            np.array([[0.5, 1.5, np.nan]], dtype=np.float32))],
            RobotState(('joint',), self.q.copy(), np.zeros(1), np.zeros(2), 0.0),
            self.index, self.index * 0.05, np.array([
                [0., -1., 0., 0.2 + self.index],
                [1., 0., 0., -0.3], [0., 0., 1., 0.9], [0., 0., 0., 1.]]), 'base')

    def step(self, command):
        if len(command.positions) != 2:
            raise ValueError('invalid command')
        self.index += 1
        self.q = np.asarray(command.positions[:-1]).copy()
        return StepResult(self.get_observation(), 0., False, False, False)

    def close(self):
        pass


def test_disabled_by_default_does_not_write(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with SimulatorBridge(FakeBackend()) as bridge:
        bridge.reset()
        bridge.step(JointPositionCommand(np.array([0.2, 0.5])))
        assert bridge.output_directory is None
    assert list(tmp_path.iterdir()) == []


def test_recording_content_and_episode_isolation(tmp_path):
    config = OutputConfig(enabled=True, directory=str(tmp_path), depth_max_m=2.0)
    with SimulatorBridge(FakeBackend(), output=config) as bridge:
        bridge.reset(seed=3)
        bridge.step(JointPositionCommand(np.array([0.2, 1.0])))
        bridge.get_observation()  # Must not create another step.
        episode = bridge.output_directory / 'episode_000000'
        step = episode / 'step_000001'
        assert json.loads((step / 'input.json').read_text()) == {'positions': [0.2, 1.0]}
        output = json.loads((step / 'output.json').read_text())
        assert output['observation']['robot_state']['joint_positions'] == [0.2]
        assert output['observation']['step_index'] == 1
        assert output['observation']['robot_base_link'] == 'base'
        np.testing.assert_allclose(output['observation']['robot_base_pose_world'],
                                   bridge.get_observation().robot_base_pose_world)
        initial = json.loads((episode / 'reset/output.json').read_text())
        assert initial['robot_base_pose_world'][0][3] == 0.2
        assert output['observation']['images'][0]['name'] == '../camera'
        rgb = np.array(Image.open(step / 'camera_000/rgb.png'))
        np.testing.assert_array_equal(rgb[0, 0], [255, 0, 0])
        gray = Image.open(step / 'camera_000/depth.png')
        assert gray.mode == 'L'
        np.testing.assert_array_equal(np.array(gray), [[191, 65, 0]])
        depth = np.load(step / 'camera_000/depth_m.npy')
        np.testing.assert_allclose(depth, [[0.5, 1.5, np.nan]])
        with pytest.raises(ValueError):
            bridge.step(JointPositionCommand(np.zeros(3)))
        assert len(list(episode.glob('step_*'))) == 1
        bridge.reset()
        bridge.step(JointPositionCommand(np.array([0.3, 0.5])))
        assert (bridge.output_directory / 'episode_000001/step_000001/output.json').exists()
        assert (episode / 'reset/output.json').exists()
        first_run = bridge.output_directory
    with SimulatorBridge(FakeBackend(), output=config) as bridge:
        bridge.reset()
        assert bridge.output_directory != first_run


def test_write_failure_reports_already_advanced_step(tmp_path, monkeypatch):
    with SimulatorBridge(FakeBackend(), OutputConfig(enabled=True, directory=str(tmp_path))) as bridge:
        bridge.reset()
        def fail(*args):
            raise OSError('disk full')
        monkeypatch.setattr(bridge._recorder, '_observation', fail)
        with pytest.raises(RuntimeError, match='Simulation step completed'):
            bridge.step(JointPositionCommand(np.array([0.2, 0.5])))
        assert bridge.get_observation().step_index == 1
        assert not list(bridge.output_directory.glob('episode_*/step_*'))
        assert not list(bridge.output_directory.glob('episode_*/.pending_*'))
