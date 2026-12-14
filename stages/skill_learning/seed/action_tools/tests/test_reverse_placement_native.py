"""Opt-in reverse descent with CUDA kinematics and forward native validation."""
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest

from roboeden_action_tools.motion import motion_settings
from roboeden_action_tools.place_planning import _contact_paths
from roboeden_action_tools.timing import Timings

pytestmark = pytest.mark.skipif(os.environ.get('ROBOEDEN_RUN_NATIVE_TESTS') != '1',
                                reason='Set ROBOEDEN_RUN_NATIVE_TESTS=1 for CUDA/native planning tests')
ROOT = Path(__file__).resolve().parents[5]


@pytest.fixture(scope='module', params=['libero_panda', 'fr3_real'])
def mp(request):
    from roboeden_robot import RobotRegistry
    return RobotRegistry(ROOT / 'resources/robots',
        native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR')).robot(request.param).motion_planning


@pytest.mark.parametrize('tilt', [0., .3, -.3])
def test_reverse_descent_preserves_contact_and_forward_coverage(mp, tilt):
    reference = mp.configuration(mp.limits.mean(axis=1))
    reference[0] += tilt
    arm = [mp.joint_names.index(n) for n in mp.ik_joint_names]
    fingers = [i for i in range(len(reference)) if i not in arm]
    contact = mp.eefk(reference[None])
    context = mp.prepare_context()
    direct = mp.ik(contact, reference_joints=reference,
        gripper={mp.joint_names[i]: reference[i] for i in fingers},
        retry_configs=reference[None, arm], num_retries=1, context=context)
    assert len(direct.valid_solutions) == 1
    start = direct.valid_solutions
    normal = np.array([np.sin(tilt), 0., np.cos(tilt)])
    diagnostics = {}
    motion = motion_settings(tomllib.loads((ROOT / 'libraries/config.toml').read_text()))
    paths, valid = _contact_paths(mp, contact, np.array([0]), start, np.array([.08]), normal,
        arm=arm, motion=motion, timing=Timings(), diagnostics=diagnostics)
    assert valid.all()
    descent = paths[0]
    np.testing.assert_array_equal(descent[-1], start[0])
    np.testing.assert_array_equal(descent[:, fingers], np.tile(start[0, fingers], (len(descent), 1)))
    fractions = np.linspace(1., 0., 1 + int(np.ceil(.08 / motion['track_spacing_m'])))
    expected = contact[0, :3, 3] + fractions[:, None] * .08 * normal
    actual = mp.eefk(descent)
    assert np.max(np.linalg.norm(actual[:, :3, 3]-expected, axis=1)) < .0011
    np.testing.assert_allclose(actual[:, :3, :3], np.repeat(contact[:, :3, :3], len(descent), axis=0), atol=.011)
    assert np.all(abs(np.diff(descent[:, arm], axis=0)) <= .25)
    assert mp.validate(descent, context=context).all()
    assert mp.validate_motions(descent[:-1], descent[1:], context=context).all()
    blocked = mp.prepare_context(spheres=np.array([[*contact[0, :3, 3], .12]]))
    assert not mp.validate_motions(descent[:-1], descent[1:], context=blocked).all()
