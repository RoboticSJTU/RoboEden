"""Robot-owned GraspGenX parameters must fail early when incompatible or stale."""
import copy,json
from pathlib import Path
import pytest
from robot_spheres_mcp.config import PROJECT
from robot_spheres_mcp.gripper_config import load as descriptor, validate_descriptor


def test_descriptor_is_selected_by_robot_profile():
    folder=PROJECT/'resources/robots/libero_panda'
    profile=json.loads((folder/'robot_config.json').read_text())
    actual=descriptor('libero_panda')
    recorded=json.loads((folder/profile['graspgenx_config']).read_text())
    assert actual.pop('source_urdf')==str(folder/profile['models']['gripper']['source_urdf'])
    recorded.pop('source_urdf')
    assets=actual.pop('source_sha256')
    assert sorted(assets.values())==sorted(recorded.pop('source_sha256').values())
    assert all(Path(p).is_relative_to(folder) and Path(p).is_file() for p in assets)
    assert actual==recorded


@pytest.mark.parametrize('invalid', ['frame','size','joint','hash','root'])
def test_reject_incompatible_descriptor(invalid):
    profile=json.loads((PROJECT/'resources/robots/libero_panda/robot_config.json').read_text())
    d=copy.deepcopy(descriptor('libero_panda'))
    if invalid=='frame':d['conventions']['approach_axis']='-Z'
    elif invalid=='size':d['sweep']['extents_open'][0]=-1
    elif invalid=='joint':d['open']['gripper0_finger_joint1']=1
    elif invalid=='hash':d['source_sha256'][d['source_urdf']]='0'*64
    else:d['root_link']='missing'
    with pytest.raises((ValueError,RuntimeError)):
        validate_descriptor(d,profile)
