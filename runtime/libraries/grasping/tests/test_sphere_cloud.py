"""Compare GPU and native gripper queries with direct point-to-sphere distances."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest
import torch

from roboeden_grasping.collision import SphereEnvironment, load_library


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_gripper_environment(monkeypatch, accelerated, empty):
    if accelerated and (not torch.cuda.is_available() or importlib.util.find_spec("warp") is None):
        pytest.skip("Requires CUDA and Warp")
    if not accelerated:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = Path(__file__).resolve().parents[4]
    lib = load_library(root / "runtime/resources/robots/fr3_real/grasping_native")
    rng = np.random.default_rng(110)
    points = rng.uniform(-1, 1, (0 if empty else 512, 3)).astype("f")
    balls = rng.uniform(-1, 1, (127, 7, 4)).astype("f")
    balls[..., 3] = rng.uniform(.02, .09, balls.shape[:2])
    radius = .005
    delta = balls[:, :, None, :3] - points
    expected = (np.linalg.norm(delta, axis=-1) > balls[:, :, None, 3] + radius).all((1, 2))
    with SphereEnvironment(lib, points, balls[..., 3], radius) as scene:
        assert scene.gpu == accelerated
        np.testing.assert_array_equal(scene.check(balls), expected)
        identity = np.eye(4)[None]
        np.testing.assert_array_equal(scene.check_poses(identity, balls[0]), expected[:1])
    with pytest.raises(RuntimeError, match="closed"):
        scene.check(balls)
