"""Measured-state precision policy against the shipped native robot models."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning import MotionPlanning, ObservedConfiguration


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module", params=["robot", "gripper"])
def model(request):
    return RobotRegistry(ROOT / "resources/robots", robot_id="libero_panda").robot(
        "libero_panda", request.param)


def test_one_ulp_at_every_joint_boundary(model):
    mp = model.motion_planning
    low, high = mp._configuration_bounds()
    for index in range(len(model.joint_names)):
        for bound, direction in ((low[index], -np.inf), (high[index], np.inf)):
            measured = model.limits.mean(axis=1)
            measured[index] = np.nextafter(np.float32(bound), np.float32(direction))
            original = measured.copy()
            with pytest.raises(ValueError, match="outside published limits"):
                model.configuration(measured)
            receipt = model.configuration_from_observation(measured)
            assert isinstance(receipt, ObservedConfiguration)
            assert receipt.adjusted
            assert receipt.clamped_joint_names == (model.joint_names[index],)
            np.testing.assert_array_equal(receipt.measured, original)
            np.testing.assert_array_equal(measured, original)
            assert receipt.configuration.dtype == np.float32
            assert receipt.configuration.flags.c_contiguous
            assert receipt.measured.dtype == receipt.boundary_correction.dtype == np.float64
            assert low[index] <= receipt.configuration[index] <= high[index]
            assert receipt.boundary_correction[index] == float(receipt.configuration[index]) - original[index]
            np.testing.assert_array_equal(mp._configurations([receipt.configuration], "measured"),
                                          receipt.configuration[None])
            # Native kinematics and collision checks accept the normalized
            # state; a collision result itself is not a limit-conversion error.
            assert np.isfinite(mp.native.eefk(receipt.configuration)).all()
            assert isinstance(mp.validate(receipt.configuration), bool)
            second = model.configuration_from_observation(receipt.configuration)
            assert not second.adjusted
            np.testing.assert_array_equal(second.boundary_correction, 0)
            for value in (receipt.measured, receipt.configuration, receipt.boundary_correction):
                assert not value.flags.writeable
            measured[:] = 0
            np.testing.assert_array_equal(receipt.measured, original)


@pytest.mark.parametrize("excursion", [.002, .01])
def test_finite_overshoot_is_projected_without_ulp_gate(model, excursion):
    low, high = model.motion_planning._configuration_bounds()
    for index in range(len(model.joint_names)):
        for bound, sign in ((low[index], -1), (high[index], 1)):
            measured = model.limits.mean(axis=1)
            measured[index] = bound + sign * excursion
            receipt = model.configuration_from_observation(measured)
            np.testing.assert_array_equal(receipt.measured, measured)
            assert receipt.reference_source == "projected"
            assert receipt.adjusted and receipt.clamped_joint_names == (model.joint_names[index],)
            assert np.all(receipt.configuration >= low) and np.all(receipt.configuration <= high)
            np.testing.assert_array_equal(model.configuration(receipt.configuration), receipt.configuration)
            with pytest.raises(ValueError):
                model.configuration(measured)


def test_explicit_recent_reference_is_complete_legal_and_owned(model):
    q = model.limits.mean(axis=1)
    measured = q.copy(); measured[0] = model.limits[0, 1] + .01
    reference = q.copy(); reference[-1] += .001
    receipt = model.configuration_from_observation(measured, reference_joints=reference)
    assert receipt.reference_source == 'provided_reference'
    np.testing.assert_array_equal(receipt.configuration, model.configuration(reference))
    np.testing.assert_array_equal(receipt.measured, measured)
    np.testing.assert_allclose(receipt.boundary_correction, receipt.configuration - measured)
    reference[:] = 0
    assert not np.array_equal(receipt.configuration, reference)
    with pytest.raises(ValueError):
        model.configuration_from_observation(measured, reference_joints=measured)
    ordinary = model.configuration_from_observation(q, reference_joints=q + .001)
    assert ordinary.reference_source == 'measured'
    np.testing.assert_array_equal(ordinary.configuration, model.configuration(q))


def test_named_inputs_invalid_inputs_and_interior_rounding(model):
    q = model.limits.mean(axis=1)
    named = dict(reversed(list(zip(model.joint_names, q))))
    receipt = model.configuration_from_observation(named)
    assert receipt.joint_names == model.joint_names
    assert not receipt.adjusted
    np.testing.assert_array_equal(receipt.measured, q)
    np.testing.assert_array_equal(receipt.boundary_correction, 0)
    np.testing.assert_array_equal(receipt.configuration, model.configuration(q))
    for invalid in (q[:-1], q[None], [np.nan] * len(q), [np.inf] * len(q),
                    {"unknown": 0}):
        with pytest.raises(ValueError):
            model.configuration_from_observation(invalid)


def test_reported_joint7_observation_uses_published_native_bounds():
    model = RobotRegistry(ROOT / "resources/robots", robot_id="libero_panda").robot("libero_panda")
    measured = np.array([.3961760997772217, .5010260939598083, -.5139060616493225,
                         -2.233696937561035, .49832072854042053, 2.6249163150787354,
                         -2.8973002433776855, .03999887406826019, -.03999999910593033])
    receipt = model.configuration_from_observation(measured)
    assert receipt.clamped_joint_names == ("robot0_joint7",)
    assert receipt.configuration[6] == np.float32(-2.8973000049591064)
    assert receipt.boundary_correction[6] == 2.384185791015625e-7
    # Exercise the public GPU/native pipeline with the converted observation.
    assert np.isfinite(model.motion_planning.eefk(receipt.configuration[None])).all()
    assert isinstance(model.motion_planning.validate(receipt.configuration), bool)
    with pytest.raises(ValueError, match="outside published limits"):
        model.configuration(measured)


@pytest.mark.parametrize("measured", [.7, 1.1])
def test_decimal_limit_rounding_stays_inside_the_strict_interval(measured):
    # Published decimals can be slightly wider than native float32 bounds.
    # Both these decimals round outside the resulting validation interval.
    mp = object.__new__(MotionPlanning)
    mp.joint_names = ("joint",)
    mp.limits = np.array([[.7, 1.1]])
    mp.native = SimpleNamespace(lower_bounds=lambda: [np.float32(.7000001)],
                               upper_bounds=lambda: [np.float32(1.0999999)])
    receipt = mp.configuration_from_observation([measured])
    assert .7 <= float(receipt.configuration[0]) <= 1.1
    assert receipt.clamped_joint_names == ("joint",)
    assert receipt.boundary_correction[0] == float(receipt.configuration[0]) - measured
    assert mp.configuration(receipt.configuration)[0] == receipt.configuration[0]


def test_interval_without_float32_state_is_rejected():
    mp = object.__new__(MotionPlanning)
    mp.joint_names = ("joint",)
    mp.limits = np.array([[.7, .7 + 1e-10]])
    mp.native = SimpleNamespace(lower_bounds=lambda: [.7], upper_bounds=lambda: [.7 + 1e-10])
    with pytest.raises(ValueError, match="no representable float32"):
        mp.configuration_from_observation([.7])


def test_explicit_reference_continues_native_planning():
    robot = RobotRegistry(ROOT / 'resources/robots').robot('libero_panda')
    mp = robot.motion_planning
    previous = robot.configuration(robot.limits.mean(axis=1))
    measured = previous.astype(float); measured[0] = robot.limits[0, 1] + .005
    state = robot.configuration_from_observation(measured, reference_joints=previous)
    goal = previous.copy(); goal[0] += .02
    result = mp.plan_trajectory(state.configuration, goal[None], time_limit=.1,
                                filtered_pointcloud=np.empty((0,3)))
    assert result.success.tolist() == [True]
    np.testing.assert_array_equal(result.trajectories[0][0], previous)
    np.testing.assert_array_equal(state.measured, measured)


@pytest.mark.parametrize('index', [0, 7])
def test_observed_connection_preserves_limits_and_rejects_collision(index):
    robot = RobotRegistry(ROOT/'resources/robots').robot('libero_panda')
    mp = robot.motion_planning
    measured = robot.limits.mean(axis=1)
    measured[index] = robot.limits[index,1] + 1e-5
    state = robot.configuration_from_observation(measured)
    context = mp.prepare_context()
    assert mp.validate_observed_motion(measured, state.configuration, context=context)
    for invalid_context in (None, object()):
        with pytest.raises(ValueError):
            mp.validate_observed_motion(measured, state.configuration, context=invalid_context)
    with pytest.raises(ValueError, match='outside published limits'):
        mp.validate_motions(measured[None], state.configuration[None], context=context)
    with pytest.raises(ValueError, match='outside published limits'):
        mp.validate_observed_motion(measured, measured, context=context)
    with pytest.raises(ValueError, match='finite'):
        mp.validate_observed_motion(np.full(len(measured),np.nan), state.configuration, context=context)
    sphere = mp.native.fk(measured.astype('f4'))[0]
    blocked = mp.prepare_context(pointcloud=[[sphere.x,sphere.y,sphere.z]], point_radius=.002)
    assert not mp.validate_observed_motion(measured, state.configuration, context=blocked)
    np.testing.assert_array_equal(state.measured, measured)


def test_observed_connection_checks_between_endpoints_with_payload():
    robot = RobotRegistry(ROOT/'resources/robots').robot('libero_panda')
    mp = robot.motion_planning
    q = robot.configuration(robot.limits.mean(axis=1))
    a,b = q.copy(),q.copy(); a[0],b[0] = -.65,.65
    transform = np.eye(4); transform[2,3] = .4
    center = (np.asarray(mp.native.eefk(q)) @ transform)[:3,3]
    context = mp.prepare_context(pointcloud=[center],
        attachment=dict(spheres=[[0,0,0,.015]], T_eef_object=transform),query_radius_range=(.001,.3))
    assert mp.validate(np.stack([a,b]), context=context).all()
    assert not mp.validate_observed_motion(a, b, context=context)
