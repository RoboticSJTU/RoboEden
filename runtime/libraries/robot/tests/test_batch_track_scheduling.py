"""Batch scheduling must preserve seed identity, attachment routing and failure prefixes."""
from pathlib import Path

import numpy as np
import pytest

from roboeden_robot import RobotRegistry


@pytest.fixture(scope="module")
def mp():
    root = Path(__file__).resolve().parents[4] / "runtime/resources/robots"
    return RobotRegistry(root, robot_id="fr3_real").robot("fr3_real").motion_planning


@pytest.fixture
def q(mp):
    return mp.configuration([0., -.4, 0., -2.17, 0., 1.78, .55, .025, .025])


@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 63, 64, 73])
def test_lane_boundaries_and_order(mp, q, count):
    world = mp.prepare_context(pointcloud=[[3., 3., 3.]])
    states = np.tile(q, (count, 1))
    states[:, 0] += np.linspace(-.1, .1, count)
    poses = mp.eefk(states)
    targets = np.repeat(poses[:, None], 3, axis=1)
    result = mp.ik_track(targets, states, context=world, num_retries=1)
    np.testing.assert_array_equal(result.valid_indices, np.column_stack((np.arange(count), np.zeros(count))))
    np.testing.assert_array_equal(result.trajectories[:, 0, 0], states)
    np.testing.assert_allclose(result.trajectories[:, 0, -1], states, atol=1e-5)


def test_read_only_and_payload_forks(mp, q):
    clear = mp.prepare_context()
    payload = dict(spheres=[[0., 0., .2, .01]], T_eef_object=np.eye(4))
    loaded = mp.fork_context(clear, attachment=payload)
    assert clear._read_only_queries and not loaded._read_only_queries
    assert mp.fork_context(loaded)._read_only_queries
    sphere = mp.native.fk(q)[-1]
    blocked = mp.prepare_context(pointcloud=[[sphere.x, sphere.y, sphere.z]])
    worlds = [clear, blocked, loaded] * 23
    poses = np.tile(mp.native.eefk(q), (len(worlds), 3, 1, 1))
    result = mp.ik_track(poses, q, group_contexts=worlds, num_retries=1)
    np.testing.assert_array_equal(result.failure_reasons[:, 0], ["", "start_collision", ""] * 23)
    np.testing.assert_array_equal(result.completed_steps[:, 0], [3, 0, 3] * 23)


def test_rejected_segment_discards_speculation(mp, q, monkeypatch):
    a, b = q.copy(), q.copy()
    a[0], b[0] = -.65, .65
    offset = np.eye(4)
    offset[2, 3] = .4
    payload = dict(spheres=[[0., 0., 0., .015]], T_eef_object=offset)
    point = (mp.native.eefk(q) @ offset)[:3, 3]
    obstacle = dict(pointcloud=[point], query_radius_range=(.001, .2))
    clear = mp.prepare_context(**obstacle)
    held = mp.prepare_context(**obstacle, attachment=payload)
    contexts = [clear, held] * 11
    targets = np.tile(mp.native.eefk(b), (len(contexts), 2, 1, 1))
    gpu = mp._cuda_kinematics()
    calls = []
    solve = gpu.ik

    def record(poses, **kwargs):
        if len(poses):
            calls.append(len(poses))
        return solve(poses, **kwargs)

    monkeypatch.setattr(gpu, "ik", record)
    result = mp.ik_track(targets, a, retry_configs=b[None, :7], max_joint_step=2,
                         group_contexts=contexts)
    np.testing.assert_array_equal(result.failure_reasons[:, 0], ["", "motion_collision"] * 11)
    np.testing.assert_array_equal(result.completed_steps[:, 0], [2, 0] * 11)
    assert np.isnan(result.trajectories[1::2, :, 1:]).all()
    assert calls == [22, 22, 11]


def test_multiple_seeds_explicit_options_and_joint_limits(mp, q):
    states = np.tile(q, (24, 1))
    states[:, 0] += np.linspace(-.05, .05, len(states))
    targets = np.repeat(mp.eefk(states)[:, None], 2, axis=1)
    seeds = np.repeat(states[:, None, :7], 3, axis=1)
    kwargs = dict(retry_configs=seeds, context=mp.prepare_context())
    normal = mp.ik_track(targets, states, **kwargs)
    configured = mp.ik_track(targets, states, joint_limits=mp.limits[:7],
                             solver_options={"max_iterations": 5}, **kwargs)
    assert normal.valid.shape == (24, 3) and normal.valid.all()
    np.testing.assert_array_equal(normal.trajectories, configured.trajectories)
    np.testing.assert_array_equal(normal.failure_reasons, configured.failure_reasons)
