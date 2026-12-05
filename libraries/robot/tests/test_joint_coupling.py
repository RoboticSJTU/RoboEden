"""Reduced coordinates preserve affine mimic semantics and reject bad sources."""
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from roboeden_robot.joint_coupling import JointCoupling

def fixture(mimic='joint="left"'):
    return ET.fromstring('<robot><joint name="left" type="prismatic"><limit lower="0" upper=".04"/></joint><joint name="right" type="prismatic"><limit lower="0" upper=".04"/><mimic '+mimic+'/></joint></robot>')

def test_reduced_and_observed_states():
    c=JointCoupling(fixture())
    assert c.independent_names==('left',)
    assert c.expand({'left':.025})=={'left':.025,'right':.025}
    assert c.expand({'left':.025,'right':.025})['right']==.025
    with pytest.raises(ValueError,match='violates'):c.expand({'left':.025,'right':.02})
    assert c.tensor_parameters(['right','left'],['left'])==([0,0],[1.,1.],[0.,0.])
    assert np.allclose(c.expand({'left':np.array([0,.02,.04])})['right'],[0,.02,.04])

def test_invalid_dependencies_and_limits():
    for mimic in ['joint="missing"','joint="right"','joint="left" multiplier="0"','joint="left" multiplier="2"']:
        with pytest.raises(ValueError):JointCoupling(fixture(mimic))

def test_affine_mirrored_joint():
    c=JointCoupling(fixture('joint="left" multiplier="-1" offset=".04"'))
    assert c.expand({'left':.01})['right']==pytest.approx(.03)
