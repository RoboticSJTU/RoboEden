"""Opt-in CUDA/native collision checks; no simulator, inference, or robot commands."""
import os
from pathlib import Path

import numpy as np
import pytest

from roboeden_action_tools.grasp_planning import _reverse_approach_targets

pytestmark = pytest.mark.skipif(os.environ.get('ROBOEDEN_RUN_NATIVE_TESTS') != '1',
                                reason='Set ROBOEDEN_RUN_NATIVE_TESTS=1 for CUDA/native planning tests')
ROOT = Path(__file__).resolve().parents[5]


@pytest.fixture(scope='module', params=['libero_panda', 'fr3_real'])
def mp(request):
    from roboeden_robot import RobotRegistry
    return RobotRegistry(ROOT / 'resources/robots',
        native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR')).robot(request.param).motion_planning


@pytest.mark.parametrize('joint_offset', [-.2, 0., .2])
def test_reverse_solution_is_valid_forward_with_fixed_fingers(mp, joint_offset):
    reference = mp.configuration(mp.limits.mean(axis=1))
    reference[0] += joint_offset
    arm = [mp.joint_names.index(n) for n in mp.ik_joint_names]
    fingers = [i for i in range(len(reference)) if i not in arm]
    # Hold a nonzero opening, rather than using a closed-gripper contact solution.
    for i in fingers:
        reference[i] = mp.limits[i, np.argmax(abs(mp.limits[i]))]
    contact = mp.eefk(reference[None])
    pre = contact.copy()
    pre[:, :3, 3] -= .08 * contact[:, :3, 2]
    context = mp.prepare_context()
    direct = mp.ik(contact, reference_joints=reference,
        gripper={mp.joint_names[i]: reference[i] for i in fingers},
        retry_configs=reference[None, arm], num_retries=1, context=context)
    assert len(direct.valid_solutions) == 1
    start = direct.valid_solutions[0]
    targets = _reverse_approach_targets(contact, pre, 8)
    result = mp.ik_track(targets, start, retry_configs=start[None, arm],
        num_retries=1, context=context, max_joint_step=.35)
    assert result.valid.all(), result.failure_reasons
    backward = result.valid_trajectories[0]
    forward = backward[::-1].copy()
    actual = mp.eefk(backward[1:])
    assert np.max(np.linalg.norm(actual[:, :3, 3]-targets[0, :, :3, 3], axis=1)) < .0011
    np.testing.assert_allclose(actual[:, :3, :3], targets[0, :, :3, :3], atol=.011)
    np.testing.assert_array_equal(forward[-1], start)
    np.testing.assert_array_equal(forward[:, fingers], np.tile(start[fingers], (len(forward), 1)))
    assert np.all(abs(np.diff(forward[:, arm], axis=0)) <= .35)
    assert mp.validate(forward, context=context).all()
    assert mp.validate_motions(forward[:-1], forward[1:], context=context).all()
    # Geometry blocking the gripper is still rejected in the reverse direction.
    blocked = mp.prepare_context(spheres=np.array([[*contact[0, :3, 3], .12]]))
    rejected = mp.ik_track(targets, start, retry_configs=start[None, arm],
        num_retries=1, context=blocked, max_joint_step=.35)
    assert not rejected.valid.any()
