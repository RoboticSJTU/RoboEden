"""Recording RGB selection and same-frame fallback without requiring CUDA."""
import numpy as np
import pytest

from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig
from roboeden_simulator_bridge import backend as module


class Camera:
    def __init__(self, value):
        self.color = np.full((3, 4, 4), value, np.float32)
        self.reads = 0

    def get_picture(self, name):
        assert name == "Color"
        self.reads += 1
        return self.color


def setup_backend(mode="auto"):
    backend = PhysicsBackend(PhysicsConfig(robot_dir=".", recording_rgb=mode))
    backend._observation = object()  # Already-rendered reset frame.
    backend._cameras = {"wrist": Camera(.25), "external": Camera(.75)}
    return backend


def cpu_pixels(camera):
    return (255 * camera.color[..., :3]).astype(np.uint8)


def test_forced_cpu_never_probes_and_mode_is_validated(monkeypatch):
    backend = setup_backend("cpu")
    monkeypatch.setattr(module, "cuda_rgb_reader", lambda: pytest.fail("unexpected probe"))
    assert backend.prepare_recording_rgb() == "cpu"
    assert not any(camera.reads for camera in backend._cameras.values())
    with pytest.raises(ValueError, match="recording_rgb"):
        setup_backend("invalid")


@pytest.mark.parametrize("reason", ["missing", "mismatch"])
def test_preflight_requires_support_and_equivalence_on_every_camera(monkeypatch, reason):
    backend = setup_backend()
    calls = []
    def factory():
        calls.append(1)
        if reason == "missing":
            raise ImportError("torch unavailable")
        return lambda c: cpu_pixels(c) if c is backend._cameras["wrist"] else np.zeros((3, 4, 3), np.uint8)
    monkeypatch.setattr(module, "cuda_rgb_reader", factory)
    assert backend.prepare_recording_rgb() == backend.prepare_recording_rgb() == "cpu"
    assert calls == [1]
    assert backend._step_index == 0


def test_mid_frame_failure_falls_back_without_rerender_drop_or_command_replay(monkeypatch):
    backend = setup_backend()
    calls = []
    def read(camera):
        calls.append(camera)
        if len(calls) == 4:  # second camera of the first post-probe frame
            raise RuntimeError("lost CUDA interop")
        return cpu_pixels(camera)
    monkeypatch.setattr(module, "cuda_rgb_reader", lambda: read)
    monkeypatch.setattr(backend, "_render", lambda: renders.append(backend._step_index))
    def advance(command):
        backend._step_index += 1
        for camera in backend._cameras.values():
            camera.color += .05
    monkeypatch.setattr(backend, "_advance", advance)
    from types import SimpleNamespace
    backend._robot_info = SimpleNamespace(control_dt=.05)
    renders = []
    for step in (1, 2):
        result = backend.step_recording(None)
        assert result.frame.step_index == step
        assert [x.name for x in result.frame.images] == list(backend._cameras)
        for image in result.frame.images:
            np.testing.assert_array_equal(image.rgb, cpu_pixels(backend._cameras[image.name]))
        assert backend.prepare_recording_rgb() == "cpu"
    assert renders == [1, 2] and len(calls) == 4
    assert [c.reads for c in backend._cameras.values()] == [2, 3]
    backend.close()
    assert backend._cuda_rgb is None and backend._recording_rgb_mode is None
