"""Opt-in native regression for deferred-depth video capture, not task validation."""
from collections import Counter
from contextlib import contextmanager
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('ROBOEDEN_NATIVE_TESTS') != '1',
                                reason='Set ROBOEDEN_NATIVE_TESTS=1 for SAPIEN/Vulkan')


class Counts:
    def __init__(self):
        self.calls = Counter()

    @contextmanager
    def span(self, name):
        self.calls[name] += 1
        yield


def test_native_rgb_only_steps_equal_dense_steps_and_materialize_depth_once():
    from robot_interface import JointPositionCommand
    from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge

    timer = Counts()
    backend = PhysicsBackend(PhysicsConfig(default_scene=False, image_width=64,
                                          image_height=48, max_episode_steps=6), timing=timer)
    with SimulatorBridge(backend) as bridge:
        initial = bridge.reset(seed=0)
        target = np.r_[initial.robot_state.joint_positions, initial.robot_state.gripper_position]
        commands = [JointPositionCommand(target + np.r_[x, np.zeros(len(target) - 1)])
                    for x in [0., .005, .01, 0.]]
        dense = [bridge.step(c).observation for c in commands]
        bridge.reset(seed=0)
        timer.calls.clear()
        frames = [bridge.step_recording(c).frame for c in commands]
        assert not any(n.startswith('convert_depth.') for n in timer.calls)
        assert not any(n == 'observation_copy' for n in timer.calls)
        final = bridge.get_observation()
        for ref, frame in zip(dense, frames):
            assert ref.step_index == frame.step_index and ref.sim_time == frame.sim_time
            for a, b in zip(ref.images, frame.images):
                np.testing.assert_array_equal(a.rgb, b.rgb)
        assert final.step_index == dense[-1].step_index
        np.testing.assert_array_equal(final.robot_state.joint_positions,
                                      dense[-1].robot_state.joint_positions)
        for ref, actual in zip(dense[-1].images, final.images):
            np.testing.assert_array_equal(ref.rgb, actual.rgb)
            np.testing.assert_array_equal(ref.depth, actual.depth)
            np.testing.assert_array_equal(ref.extras['K'], actual.extras['K'])
            assert timer.calls['convert_depth.' + actual.name] == 1
            assert timer.calls['render_camera.' + actual.name] == len(commands)
        before = timer.calls.copy()
        final.images[0].depth[:] = -123
        final.images[0].rgb[:] = 0
        again = bridge.get_observation()
        np.testing.assert_array_equal(again.images[0].depth, dense[-1].images[0].depth)
        np.testing.assert_array_equal(again.images[0].rgb, dense[-1].images[0].rgb)
        assert timer.calls['render_update'] == before['render_update']
        # Mixing normal and recording-only steps retains ordinary RGB-D behavior.
        step = bridge.step(commands[0])
        assert step.observation.step_index == 5
        recorded = bridge.step_recording(commands[0])
        assert recorded.truncated and bridge.get_observation().step_index == 6


@pytest.mark.skipif(os.environ.get('ROBOEDEN_CUDA_RECORDING_TESTS') != '1',
                    reason='Requires CUDA camera interop and CUDA-enabled PyTorch')
def test_cuda_recording_stops_with_fresh_rgbd_after_same_frame_cpu_fallback(monkeypatch):
    from roboeden_runtime.robot_session import RobotSession
    from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge
    from robot_interface import JointPositionCommand

    backend = PhysicsBackend(PhysicsConfig(default_scene=False, image_width=64, image_height=48))
    with SimulatorBridge(backend) as bridge:
        obs = bridge.reset(seed=0)
        command = np.r_[obs.robot_state.joint_positions, obs.robot_state.gripper_position]
        command[0] += .01
        reference = [bridge.step(JointPositionCommand(command)).observation for _ in range(2)]
        obs = bridge.reset(seed=0)
        assert backend.prepare_recording_rgb() == 'cuda'
        read = backend._cuda_rgb
        def fail_on_second_step(camera):
            if backend._step_index == 2:
                raise RuntimeError('simulated CUDA readback failure')
            return read(camera)
        monkeypatch.setattr(backend, '_cuda_rgb', fail_on_second_step)
        frames = []
        session = RobotSession(bridge, initial_observation=obs, on_step=frames.append,
                               recording_only_steps=True, stop_requested=lambda: len(frames) == 2)
        receipt = session.execute_trajectory([command] * 3)
        assert receipt['status'] == 'interrupted' and receipt['completed_steps'] == 2
        assert not receipt['command_outcome_unknown'] and not receipt['recording_errors']
        assert backend.prepare_recording_rgb() == 'cpu'
        for frame, ref in zip(frames, reference, strict=True):
            assert frame.step_index == ref.step_index
            for video, expected in zip(frame.images, ref.images, strict=True):
                np.testing.assert_array_equal(video.rgb, expected.rgb)
        final = session.get_observation()
        assert final.step_index == 2
        np.testing.assert_array_equal(final.robot_state.joint_positions,
                                      reference[-1].robot_state.joint_positions)
        for actual, expected in zip(final.images, reference[-1].images, strict=True):
            np.testing.assert_array_equal(actual.rgb, expected.rgb)
            np.testing.assert_array_equal(actual.depth, expected.depth)
