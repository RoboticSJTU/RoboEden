"""Exercise each public skill with a fixed plan and inspect its single actual command matrix."""
from dataclasses import dataclass
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

pick = import_module("action_skills.manipulation.grasp_with_vertical_lift")
place = import_module("action_skills.manipulation.place_on_horizontal_surface")


@dataclass
class Configuration:
    configuration: np.ndarray


@dataclass
class Snapshot:
    configuration: Configuration
    joints: np.ndarray
    T_root_eef: np.ndarray
    T_world_root: np.ndarray
    observation_id: str = "observation:1"


@pytest.fixture
def scene(tmp_path):
    joints = np.array([0., .5])
    snapshot = Snapshot(Configuration(joints.copy()), joints, np.eye(4), np.eye(4))
    controller = Mock()
    controller.robot.joint_names = ["arm", "finger"]
    controller.robot.get_parameters.return_value = dict(gripper_joint_names=["finger"],
        gripper={"open": {"finger": 1.}, "close": {"finger": 0.}})
    controller.config_path = tmp_path / "config.toml"
    controller.config_path.write_text("[grasping]\napproach_m=0.08\n"
                                      + "[motion_planning]\npoint_radius_m=0.002\n")
    controller.motion_settings = {"track_spacing_m": .02, "joint_speed_rad_s": 1.}
    controller.control_dt = 1.
    controller.settings.model_dump.return_value = {}
    controller.settings.lift_m = .12
    controller.observation.robot_state = NS(joint_names=["arm"], joint_positions=[0.], gripper_position=1.)
    controller.diagnostic_directory = None
    controller.execute_trajectory.return_value = {"status": "completed"}
    return controller, snapshot, np.arange(24, dtype=float).reshape(8, 3)


def check_submission(c, expected, gripper_phase, end):
    c.execute_trajectory.assert_called_once()
    call = c.execute_trajectory.call_args
    commands, phases = call.args
    assert [(p["name"], p["stop"] - p["start"], p["gripper"]) for p in phases] == expected
    for p in phases:
        phase_commands = commands[p["start"]:p["stop"]]
        np.testing.assert_array_equal(phase_commands[:, -1], p["gripper"])
        np.testing.assert_array_equal(phase_commands[:, 0], 0. if p["name"] == "open" else .25)
    assert call.kwargs["gripper_phase"] == gripper_phase
    np.testing.assert_array_equal(call.kwargs["final_joints"], end)
    np.testing.assert_array_equal(call.kwargs["final_eef"], np.eye(4))
    names = [call[0] for call in c.mock_calls]
    assert names.index("memory.bind_held") < names.index("execute_trajectory")


@pytest.mark.parametrize("opening,open_steps", [(1., 1), (.3, 21)])
def test_pick_command_sequence_and_feedback(scene, monkeypatch, opening, open_steps):
    c, snapshot, points = scene
    c.observation.robot_state.gripper_position = opening
    c.acquire_target.return_value = snapshot, {}, points, NS(context=object()), {}
    c.robot.motion_planning.eefk.return_value = np.eye(4)[None]
    path = np.array([[.25, 1.]])
    plan = dict(transit=path, approach=path, lift=path, pointcloud=points, attachment={})
    planner = Mock(return_value=(plan, {"selected": "chosen"}))
    monkeypatch.setattr(pick, "plan_grasp", planner)
    monkeypatch.setattr(pick, "estimate_payload_extent", lambda *args: dict(points=points, normal=[0, 0, 1]))
    result = pick.grasp_with_vertical_lift(c, NS(target_prompt="block", contact_hints=()))
    assert result == dict(status="completed", planning=dict(selected="chosen", source_observation_id="observation:1"))
    np.testing.assert_array_equal(planner.call_args.kwargs["planning_state"].configuration.configuration, [0., 1.])
    np.testing.assert_array_equal(snapshot.configuration.configuration, [0., .5])
    assert c.memory.bind_held.call_args.args[1] is points
    assert c.memory.bind_held.call_args.kwargs["estimate"] == "planned_grasp"
    check_submission(c, [("open", open_steps, 1.), ("transit", 1, 1.), ("approach", 1, 1.),
                         ("close", 30, 0.), ("lift", 1, 0.)], "close", path[-1])


def test_place_command_sequence_and_feedback(scene, monkeypatch):
    c, snapshot, points = scene
    c.capture_views.return_value = snapshot
    payload = dict(target_prompt="block", object_points=points, attachment={}, T_root_eef=np.eye(4),
                   cluster_points=points[:0], support_points=points, support_normal=[0, 0, 1],
                   evidence=dict(holding="estimated"))
    c.memory.payload.return_value = payload
    c.environment.return_value = NS(pointcloud=points, point_radius=.002)
    monkeypatch.setattr(place, "refine_payload", lambda *a, **kw: (payload, {"source": "depth"}))
    monkeypatch.setattr(place, "PlanningGeometry", Mock())
    monkeypatch.setattr(place, "box_points", lambda *a, **kw: (np.arange(8), {}))
    path = np.array([[.25, 0.]])
    planner = Mock(return_value=(dict(transit=path, descent=path, retract=path, final_joints=path[-1],
                                      final_eef=np.eye(4)), {"selected_sample": "site"}))
    monkeypatch.setattr(place, "plan_placement", planner)
    result = place.place_on_horizontal_surface(c, NS(destination="table", destination_hints=(), center_on_support=False))
    assert result == dict(status="completed", destination="table", refinement={"source": "depth"},
                          planning={"selected": "site"})
    np.testing.assert_array_equal(planner.call_args.args[1].configuration.configuration, [0., 0.])
    np.testing.assert_array_equal(snapshot.configuration.configuration, [0., .5])
    assert [call.args[0] for call in c.set_phase.call_args_list] == [
        "place_planning", "held_geometry", "destination_perception", "place_planning"]
    assert c.memory.bind_held.call_args.args[1] is payload["object_points"]
    assert c.memory.bind_held.call_args.kwargs["estimate"] == "estimated"
    check_submission(c, [("place_transit", 1, 0.), ("place_descent", 1, 0.),
                         ("release", 20, 1.), ("retreat", 1, 1.)], "release", path[-1])


def test_blocked_opening_stops_before_planning_or_execution(scene, monkeypatch):
    c, snapshot, points = scene
    c.acquire_target.return_value = snapshot, {}, points, NS(context=object()), {}
    c.robot.motion_planning.validate_observed_motion.return_value = False
    planner = Mock()
    monkeypatch.setattr(pick, "plan_grasp", planner)
    assert pick.grasp_with_vertical_lift(c, NS()) == {
        "status": "not_executed", "reason": "no_opening_connection",
    }
    planner.assert_not_called()
    c.execute_trajectory.assert_not_called()
    c.memory.bind_held.assert_not_called()
