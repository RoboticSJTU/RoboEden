"""Check the real FR3 chain, multiple layouts, streams and eager fallback."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning._jacobian import JacobianReplay


@pytest.fixture(scope="module")
def gpu():
    mp = RobotRegistry(Path("runtime/resources/robots").resolve(), robot_id="fr3_real").robot("fr3_real").motion_planning
    return mp._cuda_kinematics()


@torch.no_grad()
def test_replay_layouts_and_streams(gpu):
    replay = JacobianReplay(torch, gpu.serial)
    previous = None
    for stream in (torch.cuda.current_stream(), torch.cuda.Stream(), torch.cuda.current_stream()):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in (1, 37, 146, 57):
                for transposed in (True, False):
                    q = torch.randn((7, n) if transposed else (n, 7), device=gpu.device)
                    if transposed:
                        q = q.T
                    for i in range(3):
                        q.add_(.1)
                        ref = gpu.serial.jacobian_tensor(q, True)
                        answer = replay(q, True)
                        for x,y in zip(ref, answer, strict=True):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)
                        assert not replay.disabled and replay.entry is not None
                        assert replay.entry.layout.stream == stream.cuda_stream
                        if i:
                            assert previous is replay.entry
                        previous = replay.entry
        stream.synchronize()
    # A non-dense column slice must not evict the captured layout.
    q = torch.rand((8, 14), device=gpu.device)[:, ::2]
    replay(q, True)
    assert previous is replay.entry


@torch.no_grad()
def test_capture_failure(gpu, monkeypatch):
    replay = JacobianReplay(torch, gpu.serial)
    def fail(q, owner):
        raise RuntimeError("simulated unsupported capture")
    monkeypatch.setattr(replay, "_capture", fail)
    q = torch.zeros((8, 7), device=gpu.device)
    with pytest.warns(RuntimeWarning, match="unsupported capture"):
        actual = replay(q, True)
    assert replay.disabled and replay.entry is None
    torch.testing.assert_close(actual, gpu.serial.jacobian_tensor(q, True), rtol=0, atol=0)
    torch.testing.assert_close(replay(q + .1, True), gpu.serial.jacobian_tensor(q + .1, True), rtol=0, atol=0)


def test_concurrent_solves_and_ownership(gpu):
    seed = gpu.limits.mean(axis=1)[None, :]
    def solve(n):
        target = np.repeat(np.eye(4)[None], n, axis=0)
        target[:, 0, 3] = np.arange(n) * .01
        return gpu.ik(target, retry_configs=seed, num_retries=1, joint_limits=None,
                      solver_options={"max_iterations": 3}).solutions
    saved = solve(8)
    frozen = saved.copy()
    sizes = (4, 17, 4, 17)
    refs = {n:solve(n) for n in set(sizes)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n, result in zip(sizes, pool.map(solve, sizes), strict=True):
            np.testing.assert_array_equal(result, refs[n])
    np.testing.assert_array_equal(saved, frozen)
    assert gpu._jacobian.entry is not None
