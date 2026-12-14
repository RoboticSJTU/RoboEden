"""Focused runtime postlude regressions; simulated receipts are not physical evidence."""
import base64
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from action_skills.automatic_return import return_to_ready, ReturnSettings, CONFIG_PATH
from action_skills.settings import Settings
from roboeden_runtime.observation import png_bytes
from test_memory_and_camera_boundaries import controller, observation


class AutomaticReturnTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = observation()
        self.receipt_status = "completed"
        self.calls = []

        def execute(commands):
            self.calls.append(commands.copy())
            images = [replace(camera, rgb=camera.rgb + 10) for camera in self.raw.images]
            self.raw = replace(self.raw, images=images, step_index=self.raw.step_index + len(commands),
                               extras={"observation_id": f"epoch:{self.raw.step_index + len(commands)}",
                                       "truncated": False})
            return dict(status=self.receipt_status, observation=self.raw,
                        completed_steps=len(commands), total_steps=len(commands),
                        recording_errors=[], command_outcome_unknown=False)
        self.c = controller(self.root, SimpleNamespace(
            get_observation=lambda: self.raw, execute_trajectory=execute))
        self.c._initialize = lambda: None

    def trajectory(self, c):
        return c.execute_trajectory(np.zeros((1, 2)),
                    [{"name": "test", "start": 0, "stop": 1}],
                    final_joints=np.zeros(1), final_eef=np.eye(4))

    def run_action(self, fn=None, module="action_skills.manipulation.example", process_boundary=False):
        def action(c, request):
            return self.trajectory(c) if fn is None else fn(c)
        action.__module__ = module
        reply = self.c.run("example", {}, action, request_model=Settings, settings_model=Settings, process_boundary=process_boundary)
        self.reply = reply
        return json.loads(reply[0].text), json.loads((self.c.log.directory/"result.json").read_text())

    def test_completed_runs_once_and_preserves_both_trajectories(self):
        with patch("action_skills.automatic_return.return_to_ready", side_effect=self.trajectory) as post:
            feedback, log = self.run_action()
        self.assertEqual(post.call_count, 1)
        self.assertEqual(feedback["status"], "completed")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(log["action_steps"], 2)
        self.assertEqual(log["execution"]["completed_steps"], 2)
        self.assertEqual(log["execution"]["total_steps"], 2)
        self.assertEqual(log["primary_execution"]["completed_steps"], 1)
        self.assertEqual(len(log["executions"]), 2)
        self.assertEqual(log["final_observation_id"], "epoch:2")
        self.assertTrue((self.c.log.directory/"trajectory.npz").exists())
        self.assertEqual(len(list((self.c.log.directory/"automatic_return").glob("*/trajectory.npz"))), 1)

    def test_rgb_groups_match_primary_receipt_then_actual_endpoint(self):
        cameras = self.raw.images[:2]
        self.c.parameters["cameras"] = {cam.name: {} for cam in cameras}
        with patch("action_skills.automatic_return.return_to_ready", side_effect=self.trajectory):
            feedback, log = self.run_action()
        self.assertEqual(feedback, {"status": "completed"})
        blocks = iter(self.reply[1:])
        for group, offset, key in [("before_return", 10, "before_return_images"),
                                   ("after_return", 20, "final_images")]:
            self.assertEqual(next(blocks).text, f"Observation: {group}")
            self.assertEqual([entry["camera_id"] for entry in log[key]], [c.name for c in cameras])
            for camera, entry in zip(cameras, log[key]):
                self.assertEqual(next(blocks).text, f"Camera: {camera.name}")
                data = base64.b64decode(next(blocks).data)
                self.assertEqual(data, png_bytes(camera.rgb + offset))
                self.assertEqual((self.c.log.directory / entry["file"]).read_bytes(), data)
        self.assertEqual(list(blocks), [])

    def test_missing_final_read_never_substitutes_primary_images(self):
        with patch.object(self.c.client, "get_observation", side_effect=[self.raw, IOError()]), \
             patch("action_skills.automatic_return.return_to_ready", side_effect=self.trajectory):
            feedback, log = self.run_action()
        self.assertEqual(feedback["status"], "partial")
        self.assertIn("after_return", feedback["reason"])
        self.assertEqual(self.reply[-1].text, "Observation: after_return")
        self.assertTrue(log["before_return_images"])
        self.assertEqual(log["final_images"], [])

    def test_explicit_nonboundary_retains_endpoint(self):
        self.c.automatic_return_policy = "explicit_boundaries"
        with patch("action_skills.automatic_return.return_to_ready") as post:
            feedback, log = self.run_action()
        post.assert_not_called()
        self.assertEqual(log["action_steps"], 1)
        self.assertEqual(log["final_observation_id"], "epoch:1")
        self.assertFalse(log["return_boundary"]["triggered"])
        self.assertEqual(self.reply[1].text, "Observation: final")
        self.assertEqual(sum(b.type == "image" for b in self.reply), len(self.c.robot_camera_names))
        self.assertEqual(log["before_return_images"], [])

    def test_explicit_boundary_runs_existing_postlude_once(self):
        self.c.automatic_return_policy = "explicit_boundaries"
        with patch("action_skills.automatic_return.return_to_ready", side_effect=self.trajectory) as post:
            feedback, log = self.run_action(process_boundary=True)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(log["action_steps"], 2)
        self.assertTrue(log["return_boundary"]["triggered"])

    def test_explicit_boundary_does_not_hide_failed_or_partial_action(self):
        self.c.automatic_return_policy = "explicit_boundaries"
        for raises in (False, True):
            def fn(c):
                self.trajectory(c)
                if raises:
                    raise ValueError("bookkeeping")
                return dict(status="partial", reason="incomplete action")
            with patch("action_skills.automatic_return.return_to_ready") as post:
                feedback, log = self.run_action(fn, process_boundary=True)
            post.assert_not_called()
            self.assertEqual(log["action_steps"], 1)
            self.assertFalse(log["return_boundary"]["triggered"])

    def test_explicit_boundary_cannot_return_on_unknown_or_ap(self):
        from action_skills.automatic_return import should_return
        for manipulation, completed, unknown in [(True, True, True),(False, True, False),(True,False,False)]:
            self.assertFalse(should_return(policy="explicit_boundaries",process_boundary=True,
                manipulation=manipulation,completed=completed,outcome_unknown=unknown))

    def test_nonexecution_does_not_return(self):
        with patch("action_skills.automatic_return.return_to_ready") as post:
            self.run_action(lambda c: dict(status="not_executed"))
        post.assert_not_called()

    def test_interrupted_does_not_return(self):
        self.receipt_status = "interrupted"
        with patch("action_skills.automatic_return.return_to_ready") as post:
            self.run_action()
        post.assert_not_called()

    def test_ap_does_not_return(self):
        with patch("action_skills.automatic_return.return_to_ready") as post:
            self.run_action(module="action_skills.active_perception.example")
        post.assert_not_called()

    def test_unknown_dispatch_does_not_return(self):
        self.c.client.execute_trajectory = lambda _: (_ for _ in ()).throw(ConnectionError())
        with patch("action_skills.automatic_return.return_to_ready") as post:
            self.run_action()
        post.assert_not_called()

    def test_bookkeeping_failure_after_completed_receipt_still_returns(self):
        def fn(c):
            self.trajectory(c)
            raise ValueError("bookkeeping")
        with patch("action_skills.automatic_return.return_to_ready", side_effect=self.trajectory) as post:
            feedback, log = self.run_action(fn)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(feedback["status"], "partial")
        self.assertEqual(log["automatic_return"]["status"], "completed")

    def test_blocked_return_is_partial_with_primary_retained(self):
        with patch("action_skills.automatic_return.return_to_ready",
                   return_value=dict(status="not_executed", reason="no_return_path")):
            feedback, log = self.run_action()
        self.assertEqual(feedback["status"], "partial")
        self.assertIn("automatic return", feedback["reason"])
        self.assertEqual(log["primary_execution"]["status"], "completed")
        self.assertEqual(log["action_steps"], 1)

    def test_failed_return_retains_receipt_and_does_not_retry(self):
        with patch("action_skills.automatic_return.return_to_ready", side_effect=RuntimeError("bad target")) as post:
            feedback, log = self.run_action()
        self.assertEqual(feedback["status"], "partial")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(log["primary_execution"]["status"], "completed")

    def test_return_interruption_preserves_partial_outcome(self):
        def post(c):
            self.receipt_status = "interrupted"
            return self.trajectory(c)
        with patch("action_skills.automatic_return.return_to_ready", side_effect=post):
            feedback, log = self.run_action()
        self.assertEqual(feedback["status"], "partial")
        self.assertEqual(log["automatic_return"]["status"], "partial")
        self.assertEqual(log["action_steps"], 2)


class ReturnPlanningTests(unittest.TestCase):
    def test_empty_and_held_keep_fingers_and_use_current_geometry(self):
        import tomllib
        target = ReturnSettings.model_validate(tomllib.loads(CONFIG_PATH.read_text()))
        for held in (False, True):
            with self.subTest(held=held):
                names = tuple(f"joint{i}" for i in range(7))
                fingers = ("left", "right")
                start = np.r_[np.zeros(7), .02, .02]
                attachment = {"spheres": np.array([[0., 0., 0., .02]]), "T_eef_object": np.eye(4)}
                contexts = []
                def plan(q, goals, **kw):
                    contexts.append(kw)
                    np.testing.assert_array_equal(q[-2:], goals[0][-2:])
                    np.testing.assert_allclose(goals[0][:7], target.arm_joint_positions)
                    return SimpleNamespace(trajectories=[np.vstack((q,goals[0]))], statuses=["success"])
                mp = SimpleNamespace(plan_trajectory=plan, eefk=lambda q: np.eye(4)[None])
                robot = SimpleNamespace(joint_names=names+fingers, configuration=lambda q:q,
                    motion_planning=mp, get_parameters=lambda:dict(arm_joint_names=names,gripper_joint_names=fingers))
                snapshot = SimpleNamespace(configuration=SimpleNamespace(configuration=start),
                    T_root_eef=np.eye(4),observation_id="epoch:7")
                derived = SimpleNamespace(context="attached")
                env = SimpleNamespace(context="body",derive=lambda a:derived)
                received = []
                c = SimpleNamespace(config_path="unused",robot=robot,capture_views=lambda:snapshot,
                    memory=SimpleNamespace(state=dict(held="object" if held else None,holding_estimate="assumed"),
                                           payload=lambda pose:dict(attachment=attachment)),
                    environment=lambda s,a:env, set_phase=lambda p:None,
                    timing=SimpleNamespace(call=lambda name,fn,*a,**kw:fn(*a,**kw)),
                    log=SimpleNamespace(record=lambda *a:None),
                    observation=SimpleNamespace(robot_state=SimpleNamespace(joint_names=names,
                        joint_positions=np.zeros(7),gripper_position=.5)),
                    motion_settings={"joint_speed_rad_s":1},control_dt=.05,
                    execute_trajectory=lambda commands,*a,**kw:received.append(commands) or dict(status="completed"))
                self.assertEqual(return_to_ready(c)["status"], "completed")
                self.assertEqual(contexts[0]["context"], "attached" if held else "body")
                self.assertEqual(contexts[0]["lock_joints"], fingers)
                np.testing.assert_array_equal(received[0][:,-1], 0 if held else .5)

if __name__ == "__main__":
    unittest.main()
