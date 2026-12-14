"""Shared observation, memory, execution and logging for MCP skills."""

from functools import cached_property
import hashlib
import json
from pathlib import Path
import tomllib
import traceback
import numpy as np
from roboeden_action_tools.timing import Timings
from roboeden_action_tools.motion import motion_settings


class SkillController:
    """Run skills with shared observation, timing, diagnostic_directory and log fields."""

    def __init__(
        self,
        client,
        *,
        robot_configs,
        robot_id,
        config_path,
        output,
        observation_depth_margin_m,
        control_dt=0.05,
        inference=None,
        camera_config=None,
        network_source=None,
        network_checkpoints=None,
        debug=False,
        skill_config=None,
        log_directory=None,
        automatic_return_policy=None,
    ):
        from .automatic_return import CONFIG_PATH as return_config, ReturnSettings
        configured_return = ReturnSettings.model_validate(tomllib.loads(return_config.read_text()))
        self.automatic_return_policy = automatic_return_policy or configured_return.trigger_policy
        if self.automatic_return_policy not in ("after_each_manipulation", "explicit_boundaries"):
            raise ValueError("Unknown automatic-return trigger policy")
        self.client, self.inference = client, inference
        self.robot_configs, self.robot_id = Path(robot_configs), robot_id
        self.config_path, self.output = Path(config_path), Path(output)
        self.camera_config = camera_config
        self.network_source, self.network_checkpoints = network_source, network_checkpoints
        self.observation_depth_margin_m = observation_depth_margin_m
        self.control_dt = control_dt
        from .settings import CONFIG_PATH

        self.skill_config = CONFIG_PATH if skill_config is None else Path(skill_config)
        self.log_directory = (
            Path(log_directory) if log_directory is not None else self.output / "logs"
        )
        self.debug = debug
        self.robot = None
        self._steps = 0
        self._executions = []

    @cached_property
    def parameters(self):
        from roboeden_robot import Robot

        return Robot.load_parameters(
            self.robot_configs, self.robot_id, camera_config=self.camera_config
        )

    @cached_property
    def memory(self):
        from roboeden_action_tools.scene_memory import SceneMemory

        parameters = self.parameters
        scope = hashlib.sha256(
            json.dumps(
                [
                    parameters["configuration_fingerprint"],
                    hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return SceneMemory(self.output / "memory", scope=scope)

    def _initialize(self):
        if self.robot is not None:
            return
        from roboeden_robot import RobotRegistry

        self.robot = RobotRegistry(self.robot_configs, robot_id=self.robot_id).robot(
            self.robot_id, camera_config=self.camera_config
        )

    @cached_property
    def generator(self):
        if self.inference is not None:
            return self.inference
        from roboeden_grasping import GraspGenerator

        return GraspGenerator(
            self.robot_id,
            robot_configs=self.robot_configs,
            config_path=self.config_path,
            camera_config=self.camera_config,
            network_source=self.network_source,
            network_checkpoints=self.network_checkpoints,
        )

    @cached_property
    def robot_camera_names(self):
        return tuple(self.parameters["cameras"])

    def _robot_observation(self, observation):
        from roboeden_runtime.observation import configured_camera_observation

        return configured_camera_observation(observation, self.robot_camera_names)

    def _read_observation(self):
        observation = self._robot_observation(self.client.get_observation())
        return observation.extras["observation_id"], observation, observation.extras["truncated"]

    def environment(self, snapshot, attachment=None):
        radii = None
        if attachment is not None:
            low, high = self.robot.motion_planning.native.min_max_radii()
            balls = attachment["spheres"]
            radii = (min(low, float(balls[:, 3].min())), max(high, float(balls[:, 3].max())))
        return self.robot.prepare_vamp_environment(
            context=snapshot, config_path=self.config_path, query_radius_range=radii
        )

    @cached_property
    def motion_settings(self):
        return motion_settings(tomllib.loads(self.config_path.read_text()))

    def capture_views(self):
        from roboeden_action_tools.perception import capture_views

        return capture_views(self.robot, self.observation)

    def acquire_target(self, request, *, target_radius_m=None, max_isolated_points=None):
        from roboeden_action_tools.box_perception import acquire_target

        phase = self._phase
        self.set_phase("target_perception")
        support = getattr(request, "support_hint", None)
        result = acquire_target(
            self.capture_views(),
            request.target_prompt,
            self.environment,
            self.timing,
            camera_ids=self.settings.target_camera_ids,
            hints={h.camera_id: h.bbox_xyxy for h in request.target_hints},
            directory=self.diagnostic_directory,
            config_path=self.config_path,
            target_radius_m=(self.settings.target_cloud_radius_m
                             if target_radius_m is None else target_radius_m),
            max_isolated_points=(self.settings.target_cloud_max_isolated_points
                                 if max_isolated_points is None else max_isolated_points),
            support_hint=None if support is None else (support.camera_id, support.bbox_xyxy),
        )
        snapshot, _, points, _, views = result
        self.memory.record_observation(
            snapshot, {request.target_prompt: len(points)}, self.observation.step_index
        )
        self.log.record(
            "perception",
            dict(
                source_observation_id=snapshot.observation_id,
                target=request.target_prompt,
                point_count=len(points),
                views=views,
            ),
        )
        self.set_phase(phase)
        return result

    def execute_trajectory(self, commands, phases, *, final_joints, final_eef, gripper_phase=None):
        """Submit once, recording the planned endpoint and the execution receipt."""
        self.log.trajectory(commands, phases, final_joints, final_eef, self.control_dt)
        segment = next((p for p in phases if p["name"] == gripper_phase), None)
        state = self.memory.state
        if segment is not None:
            state["gripper_action"] = dict(
                phase=gripper_phase,
                target_opening=segment["gripper"],
                status="planned",
                acknowledged_steps=0,
                last_observation_id=self._observation_id,
            )
        state["planned_eef"] = np.asarray(final_eef).tolist()
        state["planned_joints"] = np.asarray(final_joints).tolist()
        self.memory.flush()
        self.set_phase("trajectory_execution")
        try:
            receipt = self.client.execute_trajectory(commands)
            observation = self._robot_observation(receipt.pop("observation"))
            self._execution_receipt = receipt.copy()
            self.log.record("execution", receipt)
            identifier = observation.extras["observation_id"]
        except Exception:
            self._outcome_unknown = True
            self.memory.clear("trajectory_outcome_unknown")
            raise
        self._observation_id, self.observation = identifier, observation
        self._steps += receipt["completed_steps"]
        self._executions.append(dict(receipt, artifact=self.log.id))
        self._outcome_unknown = receipt["command_outcome_unknown"]
        state.update(last_id=identifier, last_step=int(observation.step_index), valid=False)
        if segment is not None:
            count = max(0, min(receipt["completed_steps"], segment["stop"]) - segment["start"])
            completed = count == segment["stop"] - segment["start"]
            state["gripper_action"].update(
                acknowledged_steps=count,
                last_observation_id=identifier,
                status="completed" if completed else "interrupted",
            )
            if gripper_phase == "release":
                self._released = count > 0
                if completed:
                    self.memory.release(
                        observation_id=identifier,
                        step_index=observation.step_index,
                        measured_opening=observation.robot_state.gripper_position,
                    )
                    self.robot.clear_attachment()
        if state.get("held"):
            if receipt["status"] != "completed":
                state["holding_estimate"] = "uncertain"
            elif gripper_phase is None:
                state["holding_estimate"] = state.get("holding_estimate")
            else:
                state["holding_estimate"] = "assumed_from_planned_grasp"
        self.memory.flush()
        self.set_phase(
            phases[-1]["name"]
            if receipt["status"] == "completed"
            else next((p["name"] for p in phases if p["stop"] > receipt["completed_steps"]), phases[-1]["name"])
        )
        return dict(
            status="completed" if receipt["status"] == "completed" else "partial",
            reason="trajectory_executed"
            if receipt["status"] == "completed"
            else "trajectory_interrupted",
            execution=receipt,
            trajectory_artifact=self._artifact_id,
        )

    def set_phase(self, name):
        self._phase = name
        self.log.phase(name)

    def run(self, action, request, function, *, request_model, settings_model, initialize_robot=True, process_boundary=False):
        from roboeden_runtime.action_log import ActionLog
        from .settings import load_settings

        arguments = request.model_dump(mode="json") if hasattr(request, "model_dump") else request
        self.log = ActionLog(self.log_directory, action, arguments)
        self._artifact_id = self.log.id
        self.diagnostic_directory = self.log.directory if self.debug and self.log.ready else None
        self.timing = Timings(enabled=True)
        self._steps = 0
        self._executions = []
        self._execution_receipt = None
        self._released = self._outcome_unknown = False
        self._observation_id = self.observation = None
        identifier, settings, error_trace = None, None, None
        self.set_phase("read_observation")
        result = {}
        try:
            identifier, self.observation, truncated = self._read_observation()
            self._observation_id = identifier
            if truncated:
                result = dict(status="not_executed", reason="episode_ended")
            else:
                self.set_phase("request")
                request = request_model.model_validate(arguments)
                self.set_phase("configuration")
                self.settings = load_settings(
                    action, settings_model, self.config_path, self.skill_config
                )
                settings = self.settings.model_dump(mode="json")
                self.set_phase("initialize")
                if initialize_robot:
                    self._initialize()
                self.memory.synchronize(
                    identifier, self.observation.step_index, self.observation.robot_base_pose_world
                )
                result = function(self, request)
        except Exception as error:
            error_trace = traceback.format_exc()
            result = dict(
                status="partial" if self._steps or self._outcome_unknown else "failed",
                reason=str(error),
                error_type=type(error).__name__,
            )
            if self._steps or self._outcome_unknown:
                try:
                    self.memory.clear("execution_interrupted")
                except Exception as memory_error:
                    result["memory_error"] = repr(memory_error)

        # The host selects policy; callers mark only explicit process boundaries.
        from .automatic_return import should_return
        boundary = dict(policy=self.automatic_return_policy, process_boundary=bool(process_boundary))
        trigger = should_return(
            **boundary, manipulation=function.__module__.startswith("action_skills.manipulation."),
            completed=bool(self._executions and self._executions[-1]["status"] == "completed"),
            outcome_unknown=self._outcome_unknown,
            action_completed=result.get("status") == "completed" and error_trace is None,
        )
        self.log.record("return_boundary", dict(boundary, triggered=trigger))
        result["return_boundary"] = dict(boundary, triggered=trigger)
        before_return = self.observation if trigger else None  # Primary execution receipt, not action input.
        if trigger:
            result = self._automatic_return(result)
        return self._finish_action(result, identifier, settings, error_trace, before_return)

    def _automatic_return(self, result):
        """Run once after manipulation, preserving primary and postlude artifacts."""
        from roboeden_runtime.action_log import ActionLog
        from .automatic_return import return_to_ready

        parent, diagnostic, artifact = self.log, self.diagnostic_directory, self._artifact_id
        identifier = self._observation_id
        primary_receipt = self._execution_receipt
        child = ActionLog(parent.directory / "automatic_return", "return_to_ready", {})
        self.log, self._artifact_id = child, child.id
        self.diagnostic_directory = child.directory if self.debug and child.ready else None
        previous_steps = self._steps
        outcome = {}
        try:
            outcome = return_to_ready(self)
        except Exception as error:
            outcome = dict(status="failed", reason=str(error), error_type=type(error).__name__,
                           traceback=traceback.format_exc())
        finally:
            child.finish(dict(
                outcome, planner_feedback=dict(status=outcome.get("status", "failed")),
                input_observation_id=identifier, final_observation_id=self._observation_id,
                action_steps=self._steps - previous_steps,
                command_outcome_unknown=self._outcome_unknown,
            ))
            self.log, self.diagnostic_directory, self._artifact_id = parent, diagnostic, artifact
        result = dict(result, primary_execution=primary_receipt,
                      automatic_return=dict(outcome, artifact=child.id))
        if outcome.get("status") != "completed":
            result.update(status="partial", reason="automatic_return_incomplete")
        # Keep one aggregate receipt for existing log consumers; raw receipts are retained.
        self._execution_receipt = dict(
            primary_receipt,
            status="completed" if outcome.get("status") == "completed" else "partial",
            completed_steps=self._steps,
            total_steps=sum(receipt.get("total_steps", receipt["completed_steps"])
                            for receipt in self._executions),
            command_outcome_unknown=self._outcome_unknown,
            recording_errors=[error for receipt in self._executions
                              for error in receipt.get("recording_errors", [])],
        )
        return result

    def _finish_action(self, result, identifier, settings, error_trace, before_return):
        """Return phase-labeled RGB and status; keep diagnostics in the action log."""
        from .feedback import planner_reply

        # Exactly one final cached observation read for every action outcome.
        final_observation, observation_error = None, None
        self.log.phase("final_observation")
        try:
            self._observation_id, final_observation, _ = self._read_observation()
            self.observation = final_observation
        except Exception as error:
            observation_error = repr(error)
        memory = self.__dict__.get("memory")
        if memory is not None:
            try:
                memory.flush()
                result["memory"] = memory.state
            except Exception as error:
                result["memory_error"] = repr(error)
        reply, feedback_record = planner_reply(
            result, self._phase, final_observation, self.log, observation_error,
            before_return=before_return, camera_names=self.__dict__.get("robot_camera_names", ()),
        )
        self.log.finish(
            dict(
                result,
                execution=self._execution_receipt,
                executions=self._executions,
                phase=self._phase,
                action_steps=self._steps,
                input_observation_id=identifier,
                final_observation_id=self._observation_id,
                released=self._released,
                command_outcome_unknown=self._outcome_unknown,
                settings=settings,
                traceback=error_trace,
                timings=self.timing.snapshot(),
                **feedback_record,
            )
        )
        return reply
