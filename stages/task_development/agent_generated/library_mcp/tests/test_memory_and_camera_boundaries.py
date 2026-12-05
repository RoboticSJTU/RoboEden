"""CPU regressions for robot-camera isolation and current-gripper payload identity.

Run: python -B -m unittest discover -s stages/task_development/agent_generated/library_mcp/tests -v
No simulator, inference model or robot command is started.
"""
import asyncio
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from pydantic import ValidationError
from roboeden_simulator_bridge import Observation, RGBDImage, RobotState
from roboeden_runtime.bridge import ObservationBridgeHost
from roboeden_runtime.observation import configured_camera_observation, observation_payload
from roboeden_runtime.robot_session import RobotSession
from roboeden_action_tools.scene_memory import SceneMemory
from action_skills.controller import SkillController
from action_skills.contracts import PlaceRequest
from action_skills.feedback import planner_reply
from action_skills.server import create_server
from stages.task_development.agent_generated.task_planner.run import initial_input

ROOT = Path(__file__).resolve().parents[5]
PUBLIC = ('robot0_eye_in_hand', 'agentview', 'side_sensor')
BOXES = [dict(camera_id='agentview', bbox_xyxy=(.1,.1,.8,.8))]


def observation():
    cameras = [RGBDImage(name, np.full((2, 3, 3), i, np.uint8),
                        np.array([[0, np.nan, 50], [-1, np.inf, .2]], np.float32))
               for i, name in enumerate((*PUBLIC, 'evaluation', 'unknown'))]
    return Observation(cameras, RobotState(('joint',), np.zeros(1), np.zeros(1),
                       np.zeros(2), 1.), 0, 0., np.eye(4), 'base',
                       extras={'observation_id': 'epoch:0', 'truncated': False})


def controller(directory, client):
    c = SkillController(client, robot_configs=ROOT/'unused', robot_id='unused',
                        config_path=ROOT/'stages/task_development/agent_generated/config.toml', output=directory,
                        observation_depth_margin_m=0)
    c.parameters = {'cameras': {name: {} for name in PUBLIC}}
    c.memory = SceneMemory(directory/'memory', scope='test')
    c._initialize = lambda: (_ for _ in ()).throw(AssertionError('robot initialization'))
    return c


class CameraTests(unittest.TestCase):
    def test_projection_preserves_all_robot_sensors_and_raw_depth(self):
        raw = observation()
        public = configured_camera_observation(raw, PUBLIC)
        self.assertEqual(tuple(c.name for c in public.images), PUBLIC)
        self.assertEqual(len(raw.images), 5)
        self.assertIs(public.robot_state, raw.robot_state)
        self.assertIs(public.extras, raw.extras)
        for original, selected in zip(raw.images, public.images):
            self.assertIs(original.depth, selected.depth)
            np.testing.assert_array_equal(original.depth, selected.depth)
        with self.assertRaises(ValueError):
            configured_camera_observation(raw, ())
        with self.assertRaises(ValueError):
            configured_camera_observation(replace(raw, images=raw.images[-2:]), PUBLIC)

    def test_bridge_projects_cache_before_and_after_human_help(self):
        raw = observation()
        with tempfile.TemporaryDirectory() as d:
            session = RobotSession(None, initial_observation=raw,
                                   assistance={'fixture_assistance':lambda: dict(status='completed',completed_steps=0,truncated=False,observation=raw)})
            host = ObservationBridgeHost(session, Path(d)/'socket', token='test',
                                         camera_names=PUBLIC, project_observation=observation_payload)
            try:
                first = host.handle({'operation': 'get_observation', 'token': 'test'})
                last = host.handle({'operation': 'request_assistance', 'name': 'fixture_assistance', 'token': 'test',
                                    'expected_observation_id': first['observation_id']})
                for result in (first, last):
                    self.assertEqual(tuple(c['name'] for c in result['observation']['images']), PUBLIC)
                self.assertNotEqual(first['observation_id'], last['observation_id'])
                self.assertEqual(len(session.get_observation().images), 5)  # host evidence retained
            finally:
                host.close()

    def test_feedback_allowlist_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            log = SimpleNamespace(directory=Path(d), write=lambda fn: fn())
            for status in ('completed', 'failed', 'partial'):
                reply, record = planner_reply({'status': status}, 'request', observation(), log,
                                             camera_names=PUBLIC)
                self.assertEqual([x['camera_id'] for x in record['final_images']], list(PUBLIC))
                self.assertTrue(all(x.type in ('text', 'image') for x in reply))
                self.assertNotIn('evaluation', str(record))
            reply, record = planner_reply({'status': 'completed'}, '', observation(), log)
            self.assertEqual(record['final_images'], [])
            self.assertEqual(json.loads(reply[0].text)['status'], 'partial')

    def test_incomplete_before_return_group_preserves_final_views(self):
        raw = observation()
        with tempfile.TemporaryDirectory() as d:
            log = SimpleNamespace(directory=Path(d), write=lambda fn: fn())
            reply, record = planner_reply(
                dict(status="completed", return_boundary=dict(triggered=True)), "", raw, log,
                camera_names=PUBLIC, before_return=replace(raw, images=raw.images[1:]),
            )
            feedback = json.loads(reply[0].text)
            self.assertEqual(feedback["status"], "partial")
            self.assertIn("before_return", feedback["reason"])
            self.assertEqual([r["camera_id"] for r in record["before_return_images"]], list(PUBLIC[1:]))
            self.assertEqual([r["camera_id"] for r in record["final_images"]], list(PUBLIC))

    def test_feedback_marks_memory_geometry_without_claiming_fresh_confirmation(self):
        with tempfile.TemporaryDirectory() as d:
            log = SimpleNamespace(directory=Path(d), write=lambda fn: fn())
            for status in ('completed', 'not_executed', 'partial'):
                result = dict(status=status, refinement=dict(geometry_source='propagated_grasp_memory'))
                reply, _ = planner_reply(result, 'place_planning', observation(), log,
                                         camera_names=PUBLIC)
                public = json.loads(reply[0].text)
                self.assertEqual(public['status'], status)
                self.assertIn('not fresh observation', public['held_geometry'])

    def test_controller_trajectory_receipt_is_filtered(self):
        raw = observation()
        with tempfile.TemporaryDirectory() as d:
            c = controller(Path(d), SimpleNamespace(execute_trajectory=lambda commands: dict(
                observation=raw, status='completed', completed_steps=1,
                command_outcome_unknown=False)))
            c.memory.synchronize('epoch:0', 0, np.eye(4))
            c.log = MagicMock()
            c._artifact_id = 'test'
            c._observation_id = 'epoch:0'
            result = c.execute_trajectory(np.zeros((1, 2)), [{'name': 'transit', 'start': 0, 'stop': 1}], final_joints=np.zeros(1),
                                          final_eef=np.eye(4))
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(tuple(x.name for x in c.observation.images), PUBLIC)

    def test_planner_initial_input_filters_legacy_host(self):
        fake_robot = SimpleNamespace(Robot=SimpleNamespace(load_parameters=lambda *a, **kw: {'cameras': PUBLIC}))
        runtime = SimpleNamespace(robot_configs='unused', robot_id='unused', camera_config=None)
        descriptor = {'agent_config': 'unused', 'ipc_directory': '/unused', 'bridge_token': 'test'}
        with tempfile.TemporaryDirectory() as d, \
             patch.dict(sys.modules, {'roboeden_robot': fake_robot}), \
             patch('roboeden_runtime.configuration.load_runtime_configuration', return_value=runtime), \
             patch('roboeden_runtime.hosting.session.read_session', return_value=descriptor), \
             patch('roboeden_runtime.observation.RobotSessionClient') as client:
            client.return_value.get_observation.return_value = observation()
            content = initial_input({'session_file': 'unused'}, 'Move the apple', Path(d))
            record = json.loads((Path(d)/'input.json').read_text())
            self.assertEqual(set(record['images']), set(PUBLIC))
            self.assertEqual(record['excluded_cameras'], ['evaluation', 'unknown'])
            self.assertNotIn('evaluation', str(content))
            self.assertEqual(sum(x['type'] == 'localImage' for x in content), len(PUBLIC))


class HeldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.memory = SceneMemory(Path(self.tmp.name), scope='test')
        self.memory.synchronize('epoch:0', 0, np.eye(4))

    def bind(self, prompt, offset=0):
        points = np.array([[0., 0., 0.], [.02, .01, .03]]) + offset
        self.memory.bind_held(prompt, points, {'spheres': np.array([[0., 0., 0., .02]]),
                                             'T_eef_object': np.eye(4)}, np.eye(4))
        return points

    def test_current_payload_independent_of_caller_wording(self):
        for prompt in ('red apple on the table', 'empty blue bowl'):
            points = self.bind(prompt)
            # Placement has no second object description to match or guess.
            request = PlaceRequest(destination='table', destination_hints=BOXES)
            self.assertNotIn('held_object', request.model_dump())
            payload = self.memory.payload(np.eye(4))
            self.assertEqual(payload['target_prompt'], prompt)
            np.testing.assert_array_equal(payload['object_points'], points)

    def test_new_grasp_replaces_current_payload(self):
        self.bind('red apple on the table')
        points = self.bind('computer mouse', offset=1)
        payload = self.memory.payload(np.eye(4))
        self.assertEqual(payload['target_prompt'], 'computer mouse')
        np.testing.assert_array_equal(payload['object_points'], points)

    def test_missing_released_and_reset_payloads_not_reused(self):
        with self.assertRaisesRegex(ValueError, 'No held-object estimate'):
            self.memory.payload(np.eye(4))
        self.bind('red apple')
        self.memory.release(observation_id='epoch:1', step_index=1, measured_opening=1)
        with self.assertRaisesRegex(ValueError, 'No held-object estimate'):
            self.memory.payload(np.eye(4))
        self.bind('blue bowl')
        self.memory.synchronize('new:0', 0, np.eye(4))
        with self.assertRaisesRegex(ValueError, 'No held-object estimate'):
            self.memory.payload(np.eye(4))

    def test_placement_reaches_planning_using_current_payload(self):
        import importlib
        place = importlib.import_module('action_skills.manipulation.place_on_horizontal_surface')

        @dataclass
        class Configuration:
            configuration: np.ndarray

        @dataclass
        class Snapshot:
            T_root_eef: np.ndarray
            configuration: Configuration
            T_world_root: np.ndarray
            images: dict

        self.bind('red apple on the table')
        snapshot = Snapshot(np.eye(4), Configuration(np.zeros(1)), np.eye(4), {})
        base = SimpleNamespace(pointcloud=np.ones((10, 3)), point_radius=.01)
        c = SimpleNamespace(set_phase=lambda p: None, memory=self.memory,
                            robot=SimpleNamespace(get_parameters=lambda: {'gripper_joint_names': []}),
                            capture_views=lambda: snapshot, environment=lambda *a: base,
                            config_path='unused', diagnostic_directory=None, debug=False,
                            log=MagicMock(), motion_settings={}, timing=None,
                            generator=SimpleNamespace(collision_vertices=lambda: np.zeros((1, 3))),
                            settings=SimpleNamespace(retreat_m=.1, target_camera_ids=None,
                                                     pose_sampling=SimpleNamespace(model_dump=lambda: {})))
        with patch.object(place, 'without', return_value=base.pointcloud), \
             patch.object(place, 'PlanningGeometry'), \
             patch.object(place, 'box_points', return_value=(np.arange(10), {})), \
             patch.object(place, 'plan_placement', return_value=(None, {'reason': 'test_stop'})) as plan:
            result = place.place_on_horizontal_surface(c, PlaceRequest(destination_hints=BOXES))
        self.assertEqual(result['reason'], 'test_stop')
        self.assertEqual(result['refinement']['geometry_source'], 'propagated_grasp_memory')
        self.assertEqual(plan.call_args.kwargs['payload']['target_prompt'], 'red apple on the table')

    def test_mcp_schema_has_no_name_key(self):
        tools = asyncio.run(create_server(lambda: None).list_tools())
        tool = next(t for t in tools if t.name == 'place_on_horizontal_surface')
        self.assertEqual(set(tool.inputSchema['properties']), {
            'destination', 'destination_hints', 'process_boundary', 'center_on_support',
        })
        for removed in ("drop_clearance_m", "release_tilt_deg", "nest_into_matching_bowl"):
            with self.assertRaises(ValidationError):
                PlaceRequest(destination_hints=BOXES, **{removed: 1})
        self.assertIsNone(tool.outputSchema)
        with self.assertRaises(ValidationError):
            PlaceRequest(held_object='another object', destination='table')


if __name__ == '__main__':
    unittest.main()
