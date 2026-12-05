import numpy as np
import pytest
from robot_interface import JointPositionCommand, RobotInfo
from robot_interface.control import GripperPositionMap, split_command


def test_calibrated_gripper_mapping_including_reversed_units():
    mapping = GripperPositionMap([0, 0], [0.04, -0.04])
    for g in [0, 0.25, 0.5, 0.75, 1]:
        np.testing.assert_allclose(mapping.to_native(g), [0.04*g, -0.04*g])
        assert mapping.from_native(mapping.to_native(g)) == pytest.approx(g)
    angular = GripperPositionMap([1.2], [-0.4])
    np.testing.assert_allclose(angular.to_native(0.25), [0.8])
    assert mapping.from_native([0.02, -0.04]) == pytest.approx(0.75)
    assert mapping.from_native([0.05, -0.05]) == 1
    for g in [-0.1, 1.1, float('nan')]:
        with pytest.raises(ValueError): mapping.to_native(g)


def test_layout_validation_and_input_copy():
    info = RobotInfo(('a', 'b'), np.array([[-1., 1.], [-2., 2.]]), .05)
    values = np.array([.2, -.3, .4]);command = JointPositionCommand(values);values[:] = 0
    arm, grip = split_command(command, info)
    np.testing.assert_allclose(arm, [.2, -.3]);assert grip == .4
    assert info.action_names == ('a', 'b', 'gripper') and info.action_dim == 3
    np.testing.assert_allclose(info.action_limits[-1], [0, 1])
    for bad in ([0, .5], [0, 0, 0, .5], [3, 0, .5]):
        with pytest.raises(ValueError): split_command(JointPositionCommand(bad), info)
    for bad in ([0, 0, -1], [0, 0, 1.01], [0, float('nan'), .5], [[0, 0, .5]]):
        with pytest.raises(ValueError): JointPositionCommand(bad)
    command.positions[-1] = 2
    with pytest.raises(ValueError): split_command(command, info)


def test_direct_simulation_can_dispatch_outside_arm_limits():
    from robot_interface import RobotInfo
    info=RobotInfo(('joint',),np.array([[-1.,1.]]),.05)
    command=JointPositionCommand([1.2,.5])
    arm,grip=split_command(command,info,check_joint_limits=False)
    assert arm.tolist()==[1.2] and grip==.5
    with pytest.raises(ValueError):split_command(command,info)
