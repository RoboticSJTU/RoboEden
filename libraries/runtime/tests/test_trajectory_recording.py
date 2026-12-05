"""Real encoder/decoder coverage; synthetic observations are not robot-task evidence."""

import json
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import pytest

from robot_interface import (Observation, RobotState, RGBDImage, StepResult,
                             RGBFrame, RecordingFrame, RecordingStep)
from roboeden_runtime.bridge import ObservationBridgeHost
from roboeden_runtime.observation import observation_payload
from roboeden_runtime.process import RunCancelled
from roboeden_runtime.robot_session import RobotSession
from roboeden_runtime.trajectory_recording import TrajectoryRecorder


def observation(step=0):
    return Observation(
        [RGBDImage(name, np.full((32, 48, 3), step * 30, np.uint8),
                   np.ones((32, 48), np.float32)) for name in ("wrist", "external", "evaluation")],
        RobotState(("joint",), np.array([step * .01]), np.zeros(1), np.zeros(2), 1.),
        step, step * .05, np.eye(4), "base")


def endpoint(tmp_path, *, fail_at=None, stop_after=None, recording_only=False):
    state = SimpleNamespace(step=0)

    def step(command):
        if state.step == fail_at:
            raise RunCancelled("test cancellation")
        state.step += 1
        return StepResult(observation(state.step), 0., False, False, False, {})

    def step_recording(command):
        result = step(command)
        obs = result.observation
        return RecordingStep(RecordingFrame([RGBFrame(c.name, c.rgb) for c in obs.images],
                                             obs.step_index, obs.sim_time))

    recorder = TrajectoryRecorder(tmp_path, fps=20)
    session = RobotSession(
        SimpleNamespace(step=step, step_recording=step_recording,
                        supports_recording_steps=True, get_observation=lambda: observation(state.step)), initial_observation=observation(),
        on_step=recorder.append, recording_only_steps=recording_only,
        stop_requested=lambda: stop_after is not None and state.step >= stop_after)
    host = ObservationBridgeHost(
        session, tmp_path / "bridge.sock", token="test", camera_names=["wrist", "external"],
        project_observation=observation_payload, trajectory_recorder=recorder)
    return host, recorder, state


def execute(host, count):
    initial = host.handle(dict(operation="get_observation", token="test"))
    return host.handle(dict(operation="execute_trajectory", token="test",
                            expected_observation_id=initial["observation_id"],
                            positions=[[0., 1.]] * count))


def inspect_clip(root, reference, expected_frames):
    path = root / reference["manifest"]
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "finalized"
    assert set(manifest["cameras"]) == {"wrist", "external", "evaluation"}
    for camera in manifest["cameras"].values():
        assert camera["playable"] and camera["frames"] == expected_frames
        reader = imageio.get_reader(path.parent / camera["file"])
        try:
            frames = list(reader.iter_data())
            assert len(frames) == expected_frames
            assert frames[-1].shape == (32, 48, 3)
        finally:
            reader.close()
    return manifest


@pytest.mark.parametrize("recording_only", [False, True])
def test_clips_play_before_host_shutdown_and_link_execution_receipts(recording_only, tmp_path):
    host, recorder, state = endpoint(tmp_path, recording_only=recording_only)
    try:
        primary = execute(host, 3)
        first = primary["execution"]["recording"]
        manifest = inspect_clip(tmp_path, first, 4)
        assert manifest["start_observation_id"].endswith(":0")
        assert [frame["step"] for frame in manifest["frames"]] == [0, 1, 2, 3]
        assert manifest["execution_status"] == "completed"
        # Same live host accepts another trajectory, as for an automatic return.
        returned = execute(host, 2)
        second = returned["execution"]["recording"]
        assert first["recording_id"] != second["recording_id"]
        manifest = inspect_clip(tmp_path, second, 3)
        assert [frame["step"] for frame in manifest["frames"]] == [3, 4, 5]
        assert state.step == 5 and host.path.exists()
        assert returned["execution"]["recording_errors"] == []
        assert {frame["name"] for frame in primary["observation"]["images"]} == {"wrist", "external"}
    finally:
        host.close()
        recorder.close()


@pytest.mark.parametrize("recording_only", [False, True])
def test_interrupted_execution_closes_partial_motion_clip(recording_only, tmp_path):
    host, recorder, state = endpoint(tmp_path, stop_after=2, recording_only=recording_only)
    try:
        reply = execute(host, 5)
        manifest = inspect_clip(tmp_path, reply["execution"]["recording"], 3)
        assert reply["execution"]["status"] == manifest["execution_status"] == "interrupted"
        assert state.step == 2 and manifest["completed_steps"] == 2
    finally:
        host.close()
        recorder.close()


@pytest.mark.parametrize("recording_only", [False, True])
def test_host_cancellation_finalizes_available_frames(recording_only, tmp_path):
    host, recorder, _ = endpoint(tmp_path, fail_at=1, recording_only=recording_only)
    try:
        with pytest.raises(RunCancelled):
            execute(host, 3)
        path, = (tmp_path / "evidence/trajectories").glob("*/manifest.json")
        manifest = inspect_clip(tmp_path, {"manifest": str(path.relative_to(tmp_path))}, 2)
        assert manifest["execution_status"] == "interrupted"
        assert recorder.active is None
    finally:
        host.close()
        recorder.close()


@pytest.mark.parametrize("recording_only", [False, True])
def test_encoder_failure_does_not_change_motion_outcome(recording_only, tmp_path, monkeypatch):
    host, recorder, state = endpoint(tmp_path, recording_only=recording_only)
    def fail(*args, **kwargs):
        raise OSError("test encoder failure")
    monkeypatch.setattr("roboeden_runtime.trajectory_recording.imageio.get_writer", fail)
    try:
        reply = execute(host, 2)
        assert state.step == 2 and reply["execution"]["status"] == "completed"
        assert len(reply["execution"]["recording_errors"]) == 3
        assert reply["execution"]["recording"]["status"] == "partial"
    finally:
        host.close()
        recorder.close()
