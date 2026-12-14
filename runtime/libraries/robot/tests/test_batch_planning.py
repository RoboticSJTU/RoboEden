"""Public batch planning returns only complete, postprocessed, validated paths."""
from pathlib import Path
import os

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning import PlanResult

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def robot():
    return RobotRegistry(ROOT / 'runtime/resources/robots',
                         native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR')).robot('fr3_real').motion_planning


@pytest.fixture
def q(robot):
    return robot.configuration(robot.limits.mean(axis=1))


@pytest.mark.parametrize('locked', [False, True])
def test_complete_batch_with_payload_shares_environment_and_checks_final_paths(robot, q, monkeypatch, locked):
    goals = np.tile(q, (17, 1))
    goals[:, 0] += np.linspace(-.2, .2, len(goals))
    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = .4
    attachment = {'spheres': [[0, 0, 0, .015]], 'T_eef_object': transform}
    make = robot._make_environment
    environments = []

    def record(**kwargs):
        env = make(**kwargs)
        environments.append(env)
        return env

    def forbidden(*args, **kwargs):
        raise AssertionError('Batch planning must not filter input point clouds')

    monkeypatch.setattr(robot, '_make_environment', record)
    monkeypatch.setattr(robot, 'filter_self_from_pointcloud', forbidden)
    result = robot.plan_trajectory(q, goals, time_limit=2, filtered_pointcloud=[[5, 5, 5]],
                                         attachment=attachment, query_radius_range=(.001, .2),
                                         lock_joints=robot.joint_names[-2:] if locked else None)
    assert isinstance(result, PlanResult)
    assert len(environments) == 1
    assert len(result.trajectories) == 17 and result.success.all()
    assert result.total_nanoseconds >= result.search_nanoseconds > 0
    assert result.max_active_lanes == 8 and result.simd_lane_checks > result.simd_batches
    assert result.max_active_tasks == 8
    assert sorted(result.goal_indices) == list(range(17))
    for index, states in zip(result.goal_indices, result.trajectories):
        np.testing.assert_array_equal(states[0], q)
        np.testing.assert_array_equal(states[-1], goals[index])
        if locked:
            np.testing.assert_array_equal(states[:, 7:], np.tile(q[7:], (len(states), 1)))
        assert np.isfinite(states).all() and len(states) >= 2
        assert robot._validate_trajectory(states, environments[0]).valid


def test_batch_short_budget_empty_and_colliding_start(robot, q):
    empty = robot.plan_trajectory(q, np.empty((0, len(q))), time_limit=.1,
                                        filtered_pointcloud=np.empty((0, 3)))
    assert not empty.trajectories and empty.goal_indices.shape == (0,) and empty.success.shape == (0,)
    goals = np.tile(q, (17, 1))
    short = robot.plan_trajectory(q, goals, time_limit=1e-12, filtered_pointcloud=np.empty((0, 3)))
    assert not short.trajectories and short.statuses == ('timed_out',) * len(goals)
    sphere = robot.native.fk(q)[0]
    blocked = robot.plan_trajectory(q, goals, time_limit=.5,
                                          filtered_pointcloud=[[sphere.x, sphere.y, sphere.z]])
    assert not blocked.success.any() and blocked.statuses == ('invalid_start',) * len(goals)


@pytest.mark.parametrize('value', [0, -1, True, np.nan, np.inf, [1]])
def test_batch_budget_validation(robot, q, value):
    with pytest.raises(ValueError, match='time_limit'):
        robot.plan_trajectory(q, [q], time_limit=value, filtered_pointcloud=[])


def test_batch_locked_goals_and_missing_binding_are_explicit(robot, q, monkeypatch):
    goal = q.copy()
    goal[7:] = [.04, .04]
    with pytest.raises(ValueError, match='Locked joints'):
        robot.plan_trajectory(q, [goal], time_limit=.1, filtered_pointcloud=np.empty((0, 3)),
                                    lock_joints=robot.joint_names[-2:])
    monkeypatch.delattr(robot.native, 'rrtc_batch')
    with pytest.raises(NotImplementedError, match='Rebuild'):
        robot.plan_trajectory(q, [q], time_limit=.1, filtered_pointcloud=np.empty((0, 3)))


@pytest.mark.parametrize('fixed', [[], [0], [0, 7], [0, 2, 7, 8], list(range(9))])
def test_arbitrary_joint_locks_survive_full_postprocessing(robot, q, fixed):
    goals = np.tile(q, (3, 1))
    free = [i for i in range(7) if i not in fixed]
    if free:
        goals[:, free[0]] += [-.05, 0, .05]
    names = [robot.joint_names[i] for i in reversed(fixed)]
    result = robot.plan_trajectory(q, goals, time_limit=1, filtered_pointcloud=[[5, 5, 5]],
                                         lock_joints=names)
    assert result.success.all()
    assert result.locked_joints == tuple(robot.joint_names[i] for i in sorted(fixed))
    assert result.fixed_joints == {robot.joint_names[i]: float(q[i]) for i in fixed}
    for index, states in zip(result.goal_indices, result.trajectories):
        np.testing.assert_array_equal(states[-1], goals[index])
        np.testing.assert_array_equal(states[:, fixed], np.tile(q[fixed], (len(states), 1)))
        assert robot._validate_trajectory(states).valid


@pytest.mark.parametrize('names', [True, 'fr3v2_1_joint1', {'fr3v2_1_joint1': 0},
                                  ['unknown'], ['fr3v2_1_joint1', 'fr3v2_1_joint1'], [0]])
def test_invalid_joint_lock_specification(robot, q, names):
    with pytest.raises(ValueError, match='lock_joints'):
        robot.plan_trajectory(q, [q], time_limit=.1, filtered_pointcloud=np.empty((0, 3)),
                                    lock_joints=names)


def test_final_validation_failure_is_isolated_to_its_goal(robot, q, monkeypatch):
    from dataclasses import replace
    goals = np.tile(q, (2, 1))
    goals[:, 0] = [.1, .2]
    validate = robot._validate_trajectories

    def reject_one(paths, env):
        results = validate(paths, env)
        return [replace(result, waypoint_valid=np.zeros_like(result.waypoint_valid))
                if np.array_equal(states[-1], goals[0]) else result
                for states, result in zip(paths, results)]

    monkeypatch.setattr(robot, '_validate_trajectories', reject_one)
    result = robot.plan_trajectory(q, goals, time_limit=1, filtered_pointcloud=np.empty((0, 3)))
    assert result.statuses == ('postprocessing_failed', 'success')
    np.testing.assert_array_equal(result.goal_indices, [1])
    assert len(result.trajectories) == 1


def test_out_of_limit_simplification_falls_back_to_valid_raw_path(robot, q, monkeypatch):
    from types import SimpleNamespace
    goal = q.copy()
    goal[0] += .1
    out_of_bounds = q.copy()
    out_of_bounds[0] = robot.limits[0, 1] + 1

    def invalid_simplification(*args):
        path = robot.native.Path()
        for state in [q, out_of_bounds, goal]:
            path.append(state)
        return SimpleNamespace(path=path)

    monkeypatch.setattr(robot.native.CollisionContext, 'simplify', invalid_simplification)
    result = robot.plan_trajectory(q, [goal], time_limit=1, filtered_pointcloud=np.empty((0, 3)))
    assert result.success.all()
    assert robot._validate_trajectory(result.trajectories[0]).valid
    np.testing.assert_array_equal(result.trajectories[0][-1], goal)
