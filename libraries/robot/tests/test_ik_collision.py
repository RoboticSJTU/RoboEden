"""Collision-aware GPU IK screens full states; explicit kinematic IK skips geometry."""
from pathlib import Path
import os

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning import CollisionIKResult, IKResult

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module')
def robot():
    return RobotRegistry(ROOT / 'resources/robots',
                         native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR')).robot('libero_panda').motion_planning


@pytest.fixture
def q(robot):
    return robot.configuration(robot.limits.mean(axis=1))


def test_motion_batch_can_exempt_payload_while_preserving_robot_scene(robot,q,monkeypatch):
    payload_local=np.array([1.,0.,0.])
    pose=robot.eefk([q])[0]
    point=pose[:3,:3]@payload_local+pose[:3,3]
    low,high=robot.native.min_max_radii()
    plain=robot.prepare_context(pointcloud=[point])
    attached=robot.prepare_context(pointcloud=[point],
        attachment=dict(spheres=np.array([[1.,0.,0.,.01]]),T_eef_object=np.eye(4)),
        query_radius_range=(min(low,.01)*.999,max(high,.01)*1.001))
    assert robot.validate_motions([q],[q],context=plain).tolist()==[True]
    assert robot.validate_motions([q],[q],context=attached).tolist()==[False]
    # Payload exemption must not exempt the robot itself.
    ball=robot.fk([q])[0,0]
    blocked=robot.prepare_context(pointcloud=[ball[:3]])
    assert robot.validate_motions([q],[q],context=blocked).tolist()==[False]
    outside=q.copy();outside[0]=robot.limits[0,1]+1
    with pytest.raises(ValueError,match='outside published limits'):
        robot.validate_motions([outside],[q],context=plain)
    calls=[];validate=robot._validate
    def record(states,environment):
        calls.append(len(states));return validate(states,environment)
    monkeypatch.setattr(robot,'_validate',record)
    assert robot.validate_motions([q],[q],context=plain,check_starts=False).all()
    assert calls==[]
    assert robot.validate_motions([q],[q],context=plain).all() and calls==[1]
    assert robot.validate_motions(np.empty((0,len(q))),np.empty((0,len(q))),context=plain).shape==(0,)


def test_gpu_ik_checks_one_batch_and_preserves_target_retry_order(robot, q, monkeypatch):
    other = q.copy()
    other[0] += .2
    targets = robot.eefk([q, other])
    indices = [robot.joint_names.index(n) for n in robot.ik_joint_names]
    batches = []
    validate = robot._validate

    def record(states, env):
        batches.append(states.copy())
        actual = validate(states, env)
        expected = [robot.native.validate(row, env, False) for row in states]
        np.testing.assert_array_equal(actual, expected)
        return actual

    monkeypatch.setattr(robot, '_validate', record)
    result = robot.ik(targets, retry_configs=np.stack([q[indices], other[indices]]) + .01)
    assert isinstance(result, CollisionIKResult) and result.ik.device == 'cuda:0'
    assert result.solutions.shape == (2, 2, 9) and len(batches) == 1
    np.testing.assert_array_equal(batches[0], result.solutions[result.collision_checked])
    np.testing.assert_allclose(result.solutions[:, :, 7:], np.tile([.04, -.04], (2, 2, 1)), atol=1e-8)
    assert result.valid.any(axis=1).all()
    np.testing.assert_array_equal(result.valid_indices, np.argwhere(result.valid))
    np.testing.assert_array_equal(result.valid_solutions, result.solutions[result.valid])
    actual = robot.eefk(result.valid_solutions)
    np.testing.assert_allclose(actual, targets[result.valid_indices[:, 0]], atol=.011)


def test_no_scene_still_rejects_actual_self_collision(robot):
    rng = np.random.default_rng(91)
    states = rng.uniform(*robot.limits.T, (128, len(robot.joint_names))).astype('f4')
    states[:, 7:] = [.04, -.04]
    rejected = states[~robot.validate(states)]
    assert len(rejected)
    q = rejected[0]
    result = robot.ik(robot.eefk([q]), retry_configs=q[None, :7])
    assert result.ik.converged.all() and result.within_limits.all()
    assert result.collision_checked.all() and not result.collision_free.any()
    assert result.valid_solutions.shape == (0, 9)


def test_composition_masks_limits_and_nonconvergence_without_clamping(robot, q, monkeypatch):
    names = robot.ik_joint_names
    values = np.tile(q[:7], (2, 3, 1))
    values[0, 2, 0] = 10
    values[1, 0, 0] = .2
    values[1, 2, 1] = np.nan
    converged = np.array([[True, False, True], [True, True, True]])
    raw = IKResult(names, values, converged, np.zeros((2, 3)), np.zeros((2, 3)), 2, 'cuda:0')
    monkeypatch.setattr(robot._cuda_kinematics(), 'ik', lambda *args, **kwargs: raw)
    limits = robot.limits[:7].copy()
    limits[0] = [-.1, .1]
    captured = []

    def checker(states, env):
        captured.append(states.copy())
        return np.array([True, False])

    monkeypatch.setattr(robot, '_validate', checker)
    result = robot.ik([np.eye(4)] * 2, joint_limits=limits,
                           gripper={robot.joint_names[7]: .01, robot.joint_names[8]: -.02})
    np.testing.assert_array_equal(result.collision_checked, [[True, False, False], [False, True, False]])
    np.testing.assert_array_equal(result.valid, [[True, False, False], [False, False, False]])
    assert len(captured) == 1 and captured[0].shape == (2, 9)
    np.testing.assert_allclose(captured[0][:, 7:], [[.01, -.02]] * 2)
    assert result.solutions[0, 2, 0] == 10 and np.isnan(result.solutions[1, 2, 1])
    np.testing.assert_array_equal(result.valid_indices, [[0, 0]])


@pytest.mark.parametrize('batched', [False, True])
def test_gripper_overrides_reference_without_mutating_input(robot, q, batched):
    target = robot.eefk([q])
    reference = q.copy()
    reference[7:] = 0
    if batched:
        reference = reference[None, :]
    reference.setflags(write=False)
    kwargs = dict(reference_joints=reference, retry_configs=q[None, :7])
    opened = robot.ik(target, **kwargs)
    closed = robot.ik(target, gripper=dict.fromkeys(robot.joint_names[7:], 0), **kwargs)
    np.testing.assert_allclose(opened.solutions[0, 0, 7:], [.04, -.04], atol=1e-8)
    np.testing.assert_array_equal(closed.solutions[0, 0, 7:], [0, 0])
    np.testing.assert_array_equal(reference.reshape(-1)[7:], [0, 0])


def test_attachment_and_pointcloud_reach_native_collision_checker(robot, q):
    transform = np.eye(4)
    transform[2, 3] = .4
    attachment = {'spheres': [[0, 0, 0, .015]], 'T_eef_object': transform}
    target = robot.eefk([q])
    center = (target[0] @ transform)[:3, 3]
    rmin, rmax = robot.native.min_max_radii()
    result = robot.ik(target, retry_configs=q[None, :7], pointcloud=[center], attachment=attachment,
                           query_radius_range=(min(rmin, .015), max(rmax, .015)))
    assert result.ik.converged.all() and result.collision_checked.all()
    assert not result.valid.any() and result.valid_indices.shape == (0, 2)
    assert robot.ik(target, retry_configs=q[None, :7], attachment=attachment).valid.all()


def test_payload_filter_to_batch_ik_and_trajectories(robot, q):
    goal = q.copy()
    goal[0] += .1
    targets = robot.eefk([q, goal])
    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = .4
    attachment = {'spheres': [[0, 0, 0, .015]], 'T_eef_object': transform}
    center = (targets[0] @ transform)[:3, 3]
    raw_points = np.vstack([robot.fk([q])[0, :, :3], center, [5, 5, 5]])
    points = robot.filter_self_from_pointcloud(raw_points, q, attachment=attachment)
    np.testing.assert_array_equal(points, [[5, 5, 5]])
    indices = [robot.joint_names.index(name) for name in robot.ik_joint_names]
    gripper = {name: float(q[i]) for i, name in enumerate(robot.joint_names) if i not in indices}
    rmin, rmax = robot.native.min_max_radii()
    radii = (min(rmin, .015), max(rmax, .015))
    result = robot.ik(targets, gripper=gripper, pointcloud=points, attachment=attachment,
                           query_radius_range=radii, retry_configs=np.stack([q[indices], goal[indices]]))
    assert result.valid.any(axis=1).all()
    paths = robot.plan_trajectory(q, result.valid_solutions, time_limit=1.0,
                                        filtered_pointcloud=points, attachment=attachment,
                                        query_radius_range=radii, lock_joints=robot.joint_names[-2:])
    assert paths.success.all()
    for goal, states in zip(paths.goal_indices, paths.trajectories):
        target = result.valid_indices[goal, 0]
        np.testing.assert_array_equal(states[0], q)
        np.testing.assert_array_equal(states[-1], result.valid_solutions[goal])
        np.testing.assert_allclose(robot.eefk([states[-1]])[0], targets[target], atol=.011)


def test_native_errors_propagate_and_missing_simd_never_falls_back(robot, q, monkeypatch):
    target = robot.eefk([q])
    monkeypatch.setattr(robot.native, 'batch_validate_width', 0, raising=False)
    with pytest.raises(NotImplementedError, match='SIMD batch'):
        robot.ik(target, retry_configs=q[None, :7])


@pytest.mark.parametrize('verdict', [True, [1], [0.0], [[True]], [True, False]])
def test_internal_checker_must_return_exact_boolean_batch(robot, q, monkeypatch, verdict):
    monkeypatch.setattr(robot, '_validate', lambda states, env: verdict)
    with pytest.raises(RuntimeError, match='invalid boolean batch'):
        robot.ik(robot.eefk([q]), retry_configs=q[None, :7])


def test_no_eligible_candidates_skips_collision_query(robot, monkeypatch):
    def forbidden(*args):
        raise AssertionError('No collision query needed')
    monkeypatch.setattr(robot, '_validate', forbidden)
    far = np.eye(4)
    far[:3, 3] = 100
    result = robot.ik([far], num_retries=2, solver_options={'max_iterations': 2})
    assert result.solutions.shape == (1, 2, 9) and not result.collision_checked.any()
    assert not result.ik.converged.any() and result.valid_solutions.shape == (0, 9)
    empty = robot.ik(np.empty((0, 4, 4)), num_retries=3)
    assert empty.solutions.shape == (0, 3, 9) and empty.valid.shape == (0, 3)


@pytest.mark.parametrize('gripper', [{}, {'missing': 0}, [0, 0],
                                   {'gripper0_finger_joint1': .05, 'gripper0_finger_joint2': 0},
                                   {'gripper0_finger_joint1': np.nan, 'gripper0_finger_joint2': 0}])
def test_gripper_requires_complete_bounded_state(robot, gripper):
    with pytest.raises(ValueError):
        robot.ik([np.eye(4)], gripper=gripper)


def test_invalid_reference_or_native_scene_objects(robot, q):
    poses = robot.eefk([q])
    with pytest.raises(ValueError, match='one full state per target'):
        robot.ik(poses, reference_joints=[q, q])
    with pytest.raises(ValueError):
        robot.ik(poses, reference_joints=q[:7])
    with pytest.raises(TypeError):
        robot.ik(poses, robot.backend.Environment())
    with pytest.raises(ValueError, match='attachment must contain'):
        robot.ik(poses, attachment=robot.backend.Attachment(np.eye(4, dtype='f4')))


def test_actual_gripper_state_changes_collision_result(robot, q):
    closed = q.copy()
    closed[7:] = 0
    opened = closed.copy()
    opened[7:] = [.04, -.04]
    open_balls, closed_balls = robot.fk([opened, closed])
    distances = np.linalg.norm(open_balls[:, None, :3] - closed_balls[None, :, :3], axis=-1)
    clearance = (distances - closed_balls[None, :, 3]).min(axis=1)
    index = clearance.argmax()
    assert clearance[index] > .005
    points = open_balls[index:index + 1, :3]
    np.testing.assert_array_equal(robot.validate([closed, opened], pointcloud=points), [True, False])
    target = robot.eefk([closed])
    default = robot.ik(target, retry_configs=closed[None, :7], pointcloud=points)
    explicit = robot.ik(target, retry_configs=closed[None, :7], pointcloud=points,
                             gripper=dict.fromkeys(robot.joint_names[7:], 0))
    assert default.ik.converged.all() and default.collision_checked.all()
    assert not default.valid.any() and explicit.valid.all()


def test_explicit_kinematic_ik_does_not_check_collisions(robot, q, monkeypatch):
    # This entry is used for a caller-owned final contact stroke.
    target = robot.eefk(q[None])
    indices = [robot.joint_names.index(n) for n in robot.ik_joint_names]
    def forbidden(*args, **kwargs):
        raise AssertionError('Kinematic IK must not construct or check collision geometry')
    monkeypatch.setattr(robot, '_validate', forbidden)
    monkeypatch.setattr(robot, '_make_environment', forbidden)
    result = robot.ik_kinematics(target, retry_configs=q[None, indices])
    assert isinstance(result, IKResult)
    assert result.joint_names == robot.ik_joint_names
    assert result.converged.all()
    assert result.solutions.shape == (1, 1, len(indices))
