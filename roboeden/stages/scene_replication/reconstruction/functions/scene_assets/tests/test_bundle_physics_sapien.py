"""Opt-in actual SAPIEN drive check; not a robot task success test."""
import os
from pathlib import Path
import pytest
pytestmark=pytest.mark.skipif(os.environ.get('ROBOEDEN_TEST_SIM')!='1',reason='Set ROBOEDEN_TEST_SIM=1 for native simulation')

def test_loaded_drive_damping_is_not_overridden_or_doubled(tmp_path):
    from scene_assets_mcp.agent_bundle import _set_joint_damping
    from roboeden_sapien import Scene,SceneConfig,ArticulationConfig
    urdf=tmp_path/'joint.urdf'
    urdf.write_text('''<robot name="fixture"><link name="base"/><link name="moving"><inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial></link><joint name="hinge" type="revolute"><parent link="base"/><child link="moving"/><axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="20" velocity="1"/><dynamics damping="1.5" friction=".03"/></joint></robot>''')
    art=dict(name='fixture',urdf_path='joint.urdf',stiffness=7.,damping=1.5,initial_joints={'hinge':0.})
    document={'definition':{'articulations':[art]}}
    _set_joint_damping(document,tmp_path,.2)
    with Scene(SceneConfig(ground=False,gravity=(0,0,0))) as world:
        robot=world.load_articulation(ArticulationConfig(**{**art,'urdf_path':str(urdf)}))
        joint=robot.get_active_joints()[0]
        assert joint.stiffness==pytest.approx(7.)
        assert joint.damping==pytest.approx(.2)
