"""Whole-gripper exclusions affect held-object contacts only."""
from pathlib import Path
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from roboeden_robot.config import attachment_ignored_links, discover
from roboeden_robot.motion_planning.native_support import generate_model
from roboeden_robot import RobotRegistry

ROOT = Path(__file__).resolve().parents[4]


def test_subtree_policy_validation():
    urdf = ET.fromstring('''<robot><link name="arm"/><link name="palm"/>
        <link name="finger"/><joint><parent link="arm"/><child link="palm"/></joint>
        <joint><parent link="palm"/><child link="finger"/></joint></robot>''')
    profile = {'gripper_root_link': 'palm', 'attachment_collision': {'ignore_gripper': True}}
    assert attachment_ignored_links(profile, urdf) == ('finger', 'palm')
    assert attachment_ignored_links({}, urdf) == ()
    for bad in ({'ignore_gripper': 1}, {'unknown': True}):
        with pytest.raises(ValueError):
            attachment_ignored_links({**profile, 'attachment_collision': bad}, urdf)
    with pytest.raises(ValueError, match='gripper_root_link'):
        attachment_ignored_links({**profile, 'gripper_root_link': 'missing'}, urdf)


def test_only_attachment_kernels_change():
    folder = ROOT/'runtime/resources/robots/fr3_real'
    profile = json.loads((folder/'robot_config.json').read_text())
    profile['attachment_collision'] = {'ignore_gripper': True}
    links = attachment_ignored_links(profile, ET.parse(folder/'robot.urdf').getroot())
    _, baseline = generate_model(folder/'robot_vamp.hh', 'model.hh')
    _, updated = generate_model(folder/'robot_vamp.hh', 'model.hh', attachment_ignored_links=links)
    for name in ('fkcc', 'fkcc_mask', 'fkcc_debug'):
        assert updated[name] == baseline[name]
    for name in ('fkcc_attach', 'fkcc_attach_mask'):
        assert all(f'// Attachment vs. {link}\n' not in updated[name] for link in links)
        assert '// Attachment vs. fr3v2_1_link1' in updated[name]
        assert 'attachment_environment_collision' in updated[name]


def test_native_gripper_contacts_and_remaining_checks():
    registry = RobotRegistry(ROOT/'runtime/resources/robots', robot_id='fr3_real',
                             native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR'))
    robot = registry.robot('fr3_real')
    mp = robot.motion_planning
    assert robot.spec.attachment_ignored_links
    q = mp.limits.mean(axis=1).astype('f4')
    assert mp.validate(q)
    # Place tiny attachment balls at every actual gripper collision sphere.
    # The same balls as environmental obstacles must still reject the robot.
    fk = mp.fk(q[None])[0]
    # Sphere FK order comes from the native metadata, independent of the URDF order.
    gripper = registry.robot('fr3_real', 'gripper').motion_planning
    fingers = {n: q[robot.joint_names.index(n)] for n in gripper.joint_names}
    T_root_gripper = robot.gripper_root_poses(q[None], T_world_root=np.eye(4))[0]
    gs = gripper.fk(gripper.configuration(fingers)[None])[0]
    qg = gripper.configuration(fingers)
    Tg = np.linalg.inv(gripper.eefk(qg[None])[0])
    local_g = gs[:,:3] @ Tg[:3,:3].T + Tg[:3,3]
    ag = {'spheres': np.c_[local_g,np.full(len(gs),.0001)], 'T_eef_object': np.eye(4)}
    assert gripper.validate(qg, attachment=ag)
    assert gripper.validate(np.repeat(qg[None],9,axis=0), attachment=ag).all()
    assert not gripper.validate(qg, spheres=np.c_[gs[:,:3],np.full(len(gs),.0001)])
    centers = gs[:,:3] @ T_root_gripper[:3,:3].T + T_root_gripper[:3,3]
    T_eef_root = np.linalg.inv(mp.eefk(q[None])[0])
    for center in centers:
        local = center @ T_eef_root[:3,:3].T + T_eef_root[:3,3]
        a = {'spheres': np.array([[*local, .0001]]), 'T_eef_object': np.eye(4)}
        assert mp.validate(q, attachment=a)
        np.testing.assert_array_equal(mp.validate(np.repeat(q[None],9,axis=0), attachment=a), True)
        context = mp.native.CollisionContext(mp._make_environment(attachment=a))
        assert all(context.validate_motions(np.repeat(q[None],9,axis=0),np.repeat(q[None],9,axis=0)).valid)
        assert not mp.validate(q, spheres=np.array([[*center,.0001]]))
    # A held object touching the base still fails, for both scalar and SIMD calls.
    center = fk[0,:3]
    local = center @ T_eef_root[:3,:3].T + T_eef_root[:3,3]
    a = {'spheres': np.array([[*local,.0001]]), 'T_eef_object': np.eye(4)}
    assert not mp.validate(q, attachment=a)
    assert not mp.validate(np.repeat(q[None],9,axis=0), attachment=a).any()
    context = mp.native.CollisionContext(mp._make_environment(attachment=a))
    assert not any(context.validate_motions(q[None],q[None]).valid)
    # An object away from the robot remains checked against the environment.
    a = {'spheres': np.array([[0.,0.,0.,.01]]), 'T_eef_object': np.eye(4)}
    a['T_eef_object'][:3,3] = [0,0,1.]
    center = (mp.eefk(q[None])[0] @ a['T_eef_object'])[:3,3]
    assert not mp.validate(q, attachment=a, spheres=np.array([[*center,.001]]))


def test_policy_is_part_of_native_identity():
    from dataclasses import replace
    spec = discover(ROOT/'runtime/resources/robots', robot_id='fr3_real')['fr3_real/robot']
    assert replace(spec, attachment_ignored_links=('palm',)).identity() != replace(spec, attachment_ignored_links=()).identity()
