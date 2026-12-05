"""CUDA multi-track solving, global selection, and native payload motion checks."""
from pathlib import Path
import os

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning import IKTrackResult

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def robot():
    return RobotRegistry(ROOT / 'resources/robots',
                         native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR')).robot('libero_panda').motion_planning


@pytest.fixture
def q(robot):
    return robot.configuration(robot.limits.mean(axis=1))


def sequences(robot, q):
    states = np.tile(q, (2, 3, 1))
    states[0, :, 0] = [0, .03, .06]
    states[1, :, 0] = [0, -.03, -.06]
    return robot.eefk(states.reshape(-1, len(q))).reshape(2, 3, 4, 4)


def test_hundreds_of_solutions_are_a_global_limit_without_target_priority(robot, q):
    import torch
    targets = sequences(robot, q)
    torch.manual_seed(7)
    ik = robot.ik(targets[:, 0], num_solutions=100)
    assert ik.valid_solutions.shape == (100, len(q))
    assert (ik.valid.sum(axis=1) > 0).all()
    assert ik.ik.solutions.shape[1] >= 200
    assert np.count_nonzero(ik.collision_free) > 100
    np.testing.assert_array_equal(ik.valid_solutions, ik.solutions[ik.valid])
    torch.manual_seed(7)
    again = robot.ik(targets[:, 0], num_solutions=100)
    np.testing.assert_array_equal(again.valid_indices, ik.valid_indices)
    np.testing.assert_allclose(robot.eefk(ik.valid_solutions),
                               targets[ik.valid_indices[:, 0], 0], atol=.011)
    torch.manual_seed(7)
    result = robot.ik_track(targets, q, num_solutions=100)
    assert isinstance(result, IKTrackResult) and result.device == 'cuda:0'
    assert result.valid_trajectories.shape == (100, 4, len(q))
    assert result.valid.sum() == 100 and (result.valid.sum(axis=1) > 0).all()
    actual = robot.eefk(result.valid_trajectories[:, 1:].reshape(-1, len(q)))
    expected = targets[result.valid_indices[:, 0]].reshape(-1, 4, 4)
    np.testing.assert_allclose(actual, expected, atol=.011)
    assert np.all(np.abs(np.diff(result.valid_trajectories[:, :, :7], axis=1)) <= .25)
    for states in result.valid_trajectories:
        np.testing.assert_array_equal(states[:, 7:], np.tile(q[7:], (len(states), 1)))
        path = robot.native.Path()
        for state in states:
            path.append(state)
        assert path.validate(robot.backend.Environment())


def test_explicit_seeds_return_all_when_fewer_than_requested(robot, q):
    targets = sequences(robot, q)
    seeds = np.tile(q[:7], (3, 1))
    ik = robot.ik(targets[:, 0], retry_configs=seeds, num_solutions=100)
    assert ik.valid_solutions.shape == (6, len(q))
    tracked = robot.ik_track(targets, q, retry_configs=seeds, num_solutions=100)
    assert tracked.valid_trajectories.shape == (6, 4, len(q))


def test_ik_per_target_seeds_and_global_selection_only_include_accepted_states(robot, q):
    targets = sequences(robot, q)[:, 0]
    targets[0, :3, 3] = 100
    seeds = np.tile(q[:7], (2, 5, 1))
    result = robot.ik(targets, retry_configs=seeds, num_solutions=3,
                            solver_options={'max_iterations': 2})
    assert result.valid_solutions.shape == (3, len(q))
    assert not result.valid[0].any() and result.valid[1].sum() == 3
    assert result.ik.solutions.shape == (2, 5, 7)
    np.testing.assert_array_equal(result.valid_indices[:, 0], [1, 1, 1])
    with pytest.raises(ValueError, match='retry_configs'):
        robot.ik(targets, retry_configs=np.tile(q[:7], (3, 1, 1)))


def test_per_target_seeds_use_one_cuda_batch_and_one_environment(robot, q, monkeypatch):
    targets = sequences(robot, q)
    starts = np.tile(q, (2, 1))
    starts[1, 7:] = [.01, -.01]
    starts.setflags(write=False)
    seeds = np.tile(q[:7], (2, 2, 1))
    gpu = robot._cuda_kinematics()
    solve, make, validate = gpu.ik, robot._make_environment, robot._validate
    batches, environments, queries = [], [], []

    def record_solve(poses, **kwargs):
        if len(poses):
            batches.append((np.asarray(poses).shape, np.asarray(kwargs['retry_configs']).shape))
        return solve(poses, **kwargs)

    def record_make(**kwargs):
        env = make(**kwargs)
        environments.append(env)
        return env

    def record_validate(states, env):
        queries.append((np.asarray(states).shape, env))
        return validate(states, env)

    monkeypatch.setattr(gpu, 'ik', record_solve)
    monkeypatch.setattr(robot, '_make_environment', record_make)
    monkeypatch.setattr(robot, '_validate', record_validate)
    result = robot.ik_track(targets, starts, retry_configs=seeds)
    assert result.valid.all() and len(environments) == 1
    assert batches == [((2, 4, 4), (2, 2, 7)), ((4, 4, 4), (4, 1, 7)), ((4, 4, 4), (4, 1, 7))]
    assert [shape for shape, _ in queries] == [(2, 9), (4, 9), (4, 9), (4, 9)]
    assert all(env is queries[0][1] for _, env in queries)
    assert isinstance(queries[0][1], robot.native.CollisionContext)
    for (group, _), states in zip(result.valid_indices, result.valid_trajectories):
        np.testing.assert_array_equal(states[:, 7:], np.tile(starts[group, 7:], (4, 1)))


def test_payload_state_and_segment_collision_are_both_checked(robot, q):
    a, b = q.copy(), q.copy()
    a[0], b[0] = -.65, .65
    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = .4
    payload = {'spheres': [[0, 0, 0, .015]], 'T_eef_object': transform}
    poses = robot.eefk([a, q, b])
    center = (poses[1] @ transform)[:3, 3]
    radii = (.001, .2)
    kwargs = dict(start=a, retry_configs=b[None, :7], max_joint_step=2,
                  filtered_pointcloud=[center], query_radius_range=radii)
    targets = poses[None, 2:3]
    plain = robot.ik_track(targets, **kwargs)
    assert plain.valid.all()
    attached = robot.ik_track(targets, attachment=payload, **kwargs)
    assert not attached.valid.any()
    assert attached.failure_reasons[0, 0] == 'motion_collision'
    assert attached.completed_steps[0, 0] == 0
    assert np.isnan(attached.trajectories[0, 0, 1]).all()
    open_ctx = robot.prepare_context(pointcloud=[center], query_radius_range=radii)
    held_ctx = robot.prepare_context(pointcloud=[center], attachment=payload, query_radius_range=radii)
    # Identical starts and targets, different attachment: only the swept
    # segment in the held world collides. A shared world would accept both.
    routed = robot.ik_track(np.repeat(targets, 3, axis=0), a, group_contexts=[held_ctx, open_ctx, held_ctx],
                            retry_configs=b[None, :7], max_joint_step=2)
    np.testing.assert_array_equal(routed.failure_reasons[:, 0], ['motion_collision', '', 'motion_collision'])
    with pytest.raises(ValueError, match='one planning context'):
        robot.ik_track(targets, a, group_contexts=[])
    state = robot.ik_track(poses[None, 1:2], a, retry_configs=q[None, :7], max_joint_step=2,
                                 filtered_pointcloud=[center], attachment=payload, query_radius_range=radii)
    assert state.failure_reasons[0, 0] == 'state_collision'
    starts = np.stack([q, a])
    mixed = robot.ik_track(poses[[1, 0], None], starts, retry_configs=starts[:, None, :7],
                                 attachment=payload, filtered_pointcloud=[center], query_radius_range=radii)
    assert mixed.failure_reasons[0, 0] == 'start_collision'
    np.testing.assert_array_equal(mixed.valid[:, 0], [False, True])


def test_filtered_payload_cloud_tracks_and_never_filters_internally(robot, q, monkeypatch):
    targets = sequences(robot, q)
    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = .4
    payload = {'spheres': [[0, 0, 0, .015]], 'T_eef_object': transform}
    center = (targets[0, 0] @ transform)[:3, 3]
    raw = np.vstack([robot.fk([q])[0, :, :3], center, [5, 5, 5]])
    points = robot.filter_self_from_pointcloud(raw, q, attachment=payload)
    np.testing.assert_array_equal(points, [[5, 5, 5]])

    def forbidden(*args, **kwargs):
        raise AssertionError('Tracking must not filter its input point cloud')

    monkeypatch.setattr(robot, 'filter_self_from_pointcloud', forbidden)
    points.setflags(write=False)
    result = robot.ik_track(targets, q, retry_configs=q[None, :7], filtered_pointcloud=points,
                                  attachment=payload, query_radius_range=(.001, .2))
    assert result.valid.all()
    env = robot._make_environment(pointcloud=points, attachment=payload, query_radius_range=(.001, .2))
    for states in result.valid_trajectories:
        path = robot.native.Path()
        for state in states:
            path.append(state)
        assert path.validate(env)


def test_failure_prefix_and_failed_groups_do_not_stop_other_groups(robot, q):
    targets = sequences(robot, q)
    targets[0, 1, :3, 3] = 100
    result = robot.ik_track(targets, q, retry_configs=q[None, :7],
                                  solver_options={'max_iterations': 2})
    assert result.completed_steps[0, 0] == 1
    assert result.failure_reasons[0, 0] == 'ik_not_converged'
    assert np.isnan(result.trajectories[0, 0, 2:]).all()
    assert result.valid[1, 0]
    np.testing.assert_array_equal(result.valid_indices, [[1, 0]])
    jumped = robot.ik_track(sequences(robot, q)[:, 1:2], q, retry_configs=q[None, :7],
                                  max_joint_step=1e-6)
    assert not jumped.valid.any() and np.all(jumped.failure_reasons == 'joint_step')


@pytest.mark.parametrize('value', [0, -1, True, 1.5])
def test_invalid_global_counts(robot, q, value):
    poses = robot.eefk([q])
    with pytest.raises(ValueError, match='num_solutions'):
        robot.ik(poses, num_solutions=value)
    with pytest.raises(ValueError, match='num_solutions'):
        robot.ik_track(poses[None], q, num_solutions=value)


@pytest.mark.parametrize('kwargs', [
    {'max_joint_step': 0}, {'max_joint_step': [1, 2]}, {'max_joint_step': np.nan},
    {'retry_configs': np.empty((0, 7))}, {'retry_configs': np.zeros((2, 1, 7))},
    {'num_retries': 0}, {'solver_options': {'not_a_native_option': True}},
])
def test_invalid_tracking_inputs(robot, q, kwargs):
    with pytest.raises(ValueError):
        robot.ik_track(robot.eefk([q])[None], q, **kwargs)


def test_empty_batches_and_validation_of_later_targets(robot, q):
    empty = robot.ik_track(np.empty((0, 2, 4, 4)), q, num_solutions=100)
    assert empty.valid.shape == (0, 400) and empty.valid_trajectories.shape == (0, 3, 9)
    poses = sequences(robot, q)
    poses[0, 2, 0, 0] = 2
    with pytest.raises(ValueError, match='rigid'):
        robot.ik_track(poses, q)
    with pytest.raises(ValueError, match='K > 0'):
        robot.ik_track(np.empty((2, 0, 4, 4)), q)
    explicit = robot.ik_track(np.empty((0, 2, 4, 4)), q, retry_configs=q[None, :7])
    assert explicit.valid_trajectories.shape == (0, 3, 9)


def test_tracking_validates_all_start_limits_and_requires_cuda(robot, q, monkeypatch):
    targets = sequences(robot, q)
    starts = np.tile(q, (2, 1))
    starts[1, 0] = .3
    limits = robot.limits[:7].copy()
    limits[0] = [-.1, .1]
    with pytest.raises(ValueError, match='joint limits'):
        robot.ik_track(targets, starts, joint_limits=limits)
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    fresh = robot.registry.robot('libero_panda').motion_planning
    with pytest.raises(RuntimeError, match='CUDA'):
        fresh.ik_track(np.empty((0, 2, 4, 4)), q)


def test_tracking_propagates_native_errors(robot, q, monkeypatch):
    poses = sequences(robot, q)

    def broken(*args, **kwargs):
        raise RuntimeError('native diagnostic')

    monkeypatch.setattr(robot._cuda_kinematics(), 'ik', broken)
    with pytest.raises(RuntimeError, match='native diagnostic'):
        robot.ik_track(poses, q)
