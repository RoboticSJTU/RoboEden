"""SAPIEN implementation of the neutral synchronous robot interface."""
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from robot_interface import (SimulatorBackend, Observation, RGBDImage, RobotInfo,
                             RobotState, StepResult, RGBFrame, RecordingFrame, RecordingStep)
from robot_interface.control import split_command

DEFAULT_ROBOT_DIR = Path(__file__).parent / 'assets/fr3_real'
from roboeden_sapien import Scene, SceneDefinition
from ._setup import prepare_scene
from ._capture import CaptureWorkspace
from ._recording_rgb import cuda_rgb_reader
from ._gripper_hold import GripperHold, has_bilateral_contact
from roboeden_sapien.scene import CV_FROM_SAPIEN, srdf_disabled_pairs


@dataclass(frozen=True)
class PhysicsConfig:
    robot_dir: Optional[str] = None
    cameras: Optional[Tuple[str, ...]] = None  # None: all cameras in cameras.json
    image_height: Optional[int] = None
    image_width: Optional[int] = None
    control_freq: int = 20
    physics_freq: int = 2000
    max_episode_steps: Optional[int] = 1000
    near: float = 0.01
    far: float = 10.0
    # Ideal-position research environment, not a calibrated real actuator model.
    arm_stiffness: float = 1000000.0
    arm_damping: float = 2000.0
    arm_drive_mode: str = 'acceleration'
    arm_force_limit: float = 1000.0
    joint_friction: float = 0.0
    gripper_stiffness: float = 300.0
    damping: float = 40.0
    validate_joint_targets: bool = True  # Disabled only by the direct simulated-human host.
    default_scene: bool = True
    camera_config: Optional[str] = None  # Relative to robot_dir; None uses cameras.json.
    fingertip_friction: Optional[float] = 0.7  # Named pad surfaces only; None preserves materials.
    gripper_close_force_n: Optional[float] = None  # Legacy immediate force override at g=0.
    gripper_hold_force_n: Optional[float] = 10.0  # Force after bilateral contact and closure stall.

    recording_rgb: str = "auto"  # "cpu" disables optional CUDA recording readback.

    def __post_init__(self):
        if self.recording_rgb not in ("auto", "cpu"):
            raise ValueError("recording_rgb must be auto or cpu")
        if self.robot_dir is None:
            from roboeden_robot.selection import load_selection
            try:
                selected=load_selection()
            except ValueError as error:
                if 'Set ROBOEDEN_ROOT' not in str(error):raise
                directory=DEFAULT_ROBOT_DIR  # Standalone wheel's explicit release fixture.
            else:
                directory=selected.robot_dir
            object.__setattr__(self,'robot_dir',str(directory))
        for name in ('control_freq', 'physics_freq', 'max_episode_steps', 'image_height', 'image_width'):
            value = getattr(self, name)
            if value is None and name in ('image_height', 'image_width', 'max_episode_steps'):
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(name + ' must be a positive integer')
        if self.physics_freq % self.control_freq:
            raise ValueError('physics_freq must be an integer multiple of control_freq')
        if not np.isfinite([self.near, self.far]).all() or not 0 < self.near < self.far:
            raise ValueError('Require 0 < near < far')
        if not np.isfinite([self.arm_stiffness, self.gripper_stiffness, self.damping]).all() or min(self.arm_stiffness, self.gripper_stiffness, self.damping) < 0:
            raise ValueError('Drive parameters must be finite and nonnegative')
        if self.arm_drive_mode not in ('force', 'acceleration') or not np.isfinite([self.arm_damping,self.arm_force_limit,self.joint_friction]).all() or min(self.arm_damping,self.joint_friction)<0 or self.arm_force_limit<=0:
            raise ValueError('Invalid position drive configuration')
        if self.cameras is not None and (not self.cameras or len(set(self.cameras)) != len(self.cameras)
                or any(not isinstance(name, str) or not name for name in self.cameras)):
            raise ValueError('cameras must contain unique nonempty names')
        if self.fingertip_friction is not None and (
                isinstance(self.fingertip_friction, bool)
                or not np.isfinite(self.fingertip_friction) or self.fingertip_friction < 0):
            raise ValueError('fingertip_friction must be finite and nonnegative, or None')
        for name in ('gripper_close_force_n', 'gripper_hold_force_n'):
            value = getattr(self, name)
            if value is not None and (
                    isinstance(value, bool) or not np.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be finite and positive, or None')


class PhysicsBackend(SimulatorBackend):
    """Scene callback runs at reset: scene_builder(scene, numpy_random_generator)."""
    def __init__(self, config: Optional[PhysicsConfig] = None,
                 scene_builder: Optional[Callable] = None, *,
                 scene_setup: Optional[Callable] = None,
                 scene_definition: Optional[SceneDefinition] = None,
                 timing=None):
        self._timing = timing
        self.config = config or PhysicsConfig()
        self._scene_builder = scene_builder
        if scene_setup is not None and not callable(scene_setup):
            raise TypeError('scene_setup must be callable')
        if scene_definition is not None and not isinstance(scene_definition, SceneDefinition):
            raise TypeError('scene_definition must be SceneDefinition')
        self._scene_setup = scene_setup
        self._scene_definition = None if scene_definition is None else SceneDefinition.model_validate(scene_definition.model_dump())
        self._scene = None
        self._world = None
        self._robot = None
        self._cameras = {}
        self._capture_workspaces = {}
        self._recording_rgb_mode = None
        self._cuda_rgb = None
        self._links = {}
        self._joints = []
        self._finger_force_limits = []
        self._hold_fingers = ()
        self._gripper_hold = GripperHold(self.config.physics_freq)
        self._observation = None
        self._observation_dirty = False
        self._pending_rgb = None
        self._closed = False
        self._done = False
        self._step_index = 0

    def _measure(self, stage):
        timer = getattr(self, "_timing", None)
        return nullcontext() if timer is None else timer.span(stage)

    def _require_ready(self):
        if self._closed:
            raise RuntimeError('Backend is closed')
        if self._observation is None:
            raise RuntimeError('Call reset() before using the environment')

    @property
    def robot_info(self):
        self._require_ready()
        return deepcopy(self._robot_info)

    def _pose(self, matrix):
        from scipy.spatial.transform import Rotation
        m = np.asarray(matrix, dtype=float)
        if m.shape != (4, 4) or not np.isfinite(m).all():
            raise ValueError('Pose must be a finite 4x4 matrix')
        if not np.allclose(m[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(m[:3, :3]) < 0:
            raise ValueError('Pose must be a rigid transform')
        q = Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]]
        return self._sapien.Pose(m[:3, 3], q)

    def reset(self, seed=None):
        if self._closed:
            raise RuntimeError('Backend is closed')
        self._release_scene()
        import sapien
        self._sapien = sapien
        try:
            with self._measure("scene_initialization"):
                self._build_scene(np.random.default_rng(seed))
            self._step_index = 0
            self._done = False
            self._observation = self._capture()
        except Exception:
            self._release_scene()
            raise
        return self.get_observation()

    def _build_scene(self, rng):
        setup = prepare_scene(self.config, self._scene_definition)
        data = self._data = setup.data
        arm_names, finger_names = setup.arm_names, setup.finger_names
        self._gripper_map = setup.gripper_map
        self._world = setup.definition.build(Scene)
        scene = self._world.native
        self._scene = scene
        robot = self._world._robots['robot']['robot']
        self._robot = robot
        from ._materials import configure_fingertip_friction
        configure_fingertip_friction(robot, Path(self.config.robot_dir) / 'robot.urdf',
                                     finger_names, self.config.fingertip_friction)
        robot.set_root_pose(self._pose(data['initial_robot_base_pose_world']))
        self._joints = robot.get_active_joints()
        names = [joint.name for joint in self._joints]
        if set(names) != set(arm_names + finger_names):
            raise ValueError('Configured joint names must cover all movable URDF joints exactly')
        self._arm_indices = [names.index(name) for name in arm_names]
        self._finger_indices = [names.index(name) for name in finger_names]
        limits = np.asarray(robot.get_qlimits(), dtype=float)
        q0 = np.array([data['reference_joint_positions'][name] for name in names],dtype=np.float32)
        if not np.isfinite(q0).all() or np.any(q0 < limits[:, 0]) or np.any(q0 > limits[:, 1]):
            raise ValueError('Initial joint positions exceed limits')
        finger_limits = limits[self._finger_indices]
        for endpoint in (self._gripper_map.closed, self._gripper_map.opened):
            if np.any(endpoint < finger_limits[:, 0] - 1e-7) or np.any(endpoint > finger_limits[:, 1] + 1e-7):
                raise ValueError('Calibrated gripper endpoints exceed joint limits')
        robot.set_qpos(q0)
        self._arm_target = q0[self._arm_indices].copy()
        efforts = setup.efforts
        self._finger_force_limits = [efforts[names[i]] for i in self._finger_indices]
        if (self.config.gripper_hold_force_n is not None
                and len(self._finger_indices) == 2
                and all(self._joints[i].type == 'prismatic' for i in self._finger_indices)
                and min(self._finger_force_limits) >= self.config.gripper_hold_force_n):
            self._hold_fingers = tuple(self._joints[i].get_child_link() for i in self._finger_indices)
        for joint, value in zip(self._joints, q0):
            joint.set_friction(self.config.joint_friction)
            if joint.name in finger_names:
                # Preserve compliant, force-limited physical grasp contacts.
                joint.set_drive_property(stiffness=self.config.gripper_stiffness, damping=self.config.damping, force_limit=efforts[joint.name])
            else:
                joint.set_drive_property(stiffness=self.config.arm_stiffness, damping=self.config.arm_damping,
                                         force_limit=self.config.arm_force_limit, mode=self.config.arm_drive_mode)
            joint.set_drive_velocity_target(0.)
            joint.set_drive_target(float(value))
        self._robot_info = RobotInfo(arm_names, limits[self._arm_indices].copy(), 1.0 / self.config.control_freq)
        self._links = {link.name: link for link in robot.get_links()}
        self._base_link = data['base_link']
        if self._base_link not in self._links:
            raise ValueError('Configured base link does not exist')
        self._cameras = dict(self._world._cameras)
        if self._scene_setup is not None:
            self._scene_setup(self._world, rng)
            self._cameras = dict(self._world._cameras)
        if self._scene_builder is not None:
            self._scene_builder(scene, rng)

    @property
    def scene(self) -> Scene:
        """The current scene; reset invalidates previous scene/actor handles."""
        self._require_ready()
        return self._world

    def _render(self):
        with self._measure("render_update"):
            self._scene.update_render()
        # Submit every camera at the same physical state before waiting for
        # readback. No simulation or scene mutation occurs between submissions.
        for name, camera in self._cameras.items():
            with self._measure('render_camera.' + name):
                camera.take_picture()

    def _workspace(self, color):
        key = (color.shape[:2], color.dtype.str)
        if key not in self._capture_workspaces:
            self._capture_workspaces[key] = CaptureWorkspace(*key)
        return self._capture_workspaces[key]

    def _use_cpu_recording(self, error):
        self._cuda_rgb = None
        self._recording_rgb_mode = "cpu"
        logging.getLogger(__name__).info("Using CPU recording readback: %s", error)

    def prepare_recording_rgb(self):
        """Select once per scene, without rendering or advancing the robot."""
        self._require_ready()
        if self._recording_rgb_mode is None:
            self._recording_rgb_mode = "cpu"
            if self.config.recording_rgb == "auto" and self._cameras:
                try:
                    read = cuda_rgb_reader()
                    for name, camera in self._cameras.items():
                        color = camera.get_picture("Color")
                        if not np.array_equal(self._workspace(color).rgb(color), read(camera)):
                            raise ValueError(f"Recording RGB mismatch for {name}")
                except Exception as error:
                    self._use_cpu_recording(error)
                else:
                    self._cuda_rgb = read
                    self._recording_rgb_mode = "cuda"
        return self._recording_rgb_mode

    def _capture_recording(self):
        self._render()
        images = []
        for name, camera in self._cameras.items():
            if self._cuda_rgb is not None:
                with self._measure('gpu_pack_and_readback.' + name):
                    try:
                        rgb = self._cuda_rgb(camera)
                    except Exception as error:
                        # Read this very frame on CPU. Never render again or retry motion.
                        self._use_cpu_recording(error)
                    else:
                        images.append(RGBFrame(name, rgb))
                        continue
            with self._measure('readback_camera.' + name):
                color = camera.get_picture('Color')
            with self._measure('convert_rgb.' + name):
                images.append(RGBFrame(name, self._workspace(color).rgb(color)))
        return RecordingFrame(images, self._step_index,
                              self._step_index * self._robot_info.control_dt)

    def _capture(self, recorded=None):
        # Complete the last recorded state without rendering or moving again.
        if recorded is None:
            self._render()
        pixels = {} if recorded is None else {c.name: c.rgb for c in recorded.images}
        images = []
        for name, camera in self._cameras.items():
            with self._measure('readback_camera.' + name):
                color = camera.get_picture('Color') if recorded is None else None
                position = camera.get_picture('Position')
            workspace = self._workspace(position if color is None else color)
            with self._measure('convert_rgb.' + name):
                rgb = workspace.rgb(color) if recorded is None else pixels[name]
            with self._measure('convert_depth.' + name):
                depth = workspace.depth(position, self._data['camera_depth_ranges_m'].get(name))
            with self._measure('camera_metadata.' + name):
                intr=next((c['intrinsics'] for c in self._data['cameras'] if c['name']==name), {})
                offset=float(intr.get('pixel_center_offset',.5))
                optical_K=camera.get_intrinsic_matrix().copy()
                optical_K[0,2]-=.5-offset;optical_K[1,2]-=.5-offset
                images.append(RGBDImage(name, rgb, depth,
                    {'K': optical_K,
                     'camera_axes': 'opencv', 'invalid_depth': 0.0,
                     'depth_range_m': self._data['camera_depth_ranges_m'].get(name),
                     'pixel_center_offset': offset}))
        with self._measure('robot_state_readback'):
            q = self._robot.get_qpos()
            qvel = self._robot.get_qvel()
            fingers = q[self._finger_indices].copy()
            state = RobotState(self._robot_info.joint_names, q[self._arm_indices].copy(),
                               qvel[self._arm_indices].copy(), fingers, self._gripper_map.from_native(fingers))
            self._observation_dirty = False
            self._pending_rgb = None
            return Observation(images, state, self._step_index, self._step_index * self._robot_info.control_dt,
                               self._links[self._base_link].entity.pose.to_transformation_matrix().astype(np.float64), self._base_link)

    def get_observation(self):
        self._require_ready()
        if self._observation_dirty:
            self._observation = self._capture(self._pending_rgb)
        with self._measure("observation_copy"):
            return deepcopy(self._observation)

    def step(self, command):
        arm_target, gripper, native = self._advance(command)
        self._observation = self._capture()
        return StepResult(self.get_observation(), 0.0, False, self._done, False,
                          {'gripper_target': gripper, 'gripper_native_target': native,
                           'arm_target': arm_target.copy(), 'command_id': self._step_index})

    def step_recording(self, command):
        """Same physics as step(); defer depth readback until observation is needed."""
        if self._recording_rgb_mode is None:
            self.prepare_recording_rgb()
        self._advance(command)
        self._pending_rgb = self._capture_recording()
        return RecordingStep(self._pending_rgb, truncated=self._done)

    def _advance(self, command):
        self._require_ready()
        if self._done:
            raise RuntimeError('Episode ended; call reset()')
        arm_target, gripper = split_command(command, self._robot_info, check_joint_limits=self.config.validate_joint_targets)
        native = self._gripper_map.to_native(gripper)
        self._observation_dirty = True
        self._pending_rgb = None
        hold = self._gripper_hold
        if gripper != 0.0:
            hold.clear()
        detect_stall = (gripper == 0.0 and bool(self._hold_fingers)
                        and self.config.gripper_close_force_n is None and not hold.latched)
        if detect_stall:
            signs = np.sign(self._gripper_map.span)
        finger_forces = self._configure_gripper_command(gripper, native)
        # A control-period position is an endpoint, not an instantaneous jump.
        # Interpolate inside the simulator and provide the matching velocity:
        # accurate endpoint tracking without a stop/start impulse every 50 ms.
        previous = self._arm_target.copy()
        velocity = (arm_target - previous) * self.config.control_freq
        substeps = self.config.physics_freq // self.config.control_freq
        # Position and velocity are held together for a full physics tick.
        # Sampling position at its far end leads a moving ramp. Back it up
        # by a quarter tick (native FR3 tracking at 240 and 2000 Hz);
        # keep direct endpoint commands when there is no substepping.
        compensated = substeps > 1 and self.config.arm_drive_mode == 'acceleration' and self.config.arm_damping > 0
        sample_offset = 0.75 if compensated else 1.0
        with self._measure('physics_and_drives'):
            for substep in range(substeps):
                target = previous + (arm_target - previous) * (substep + sample_offset) / substeps
                for index, position, speed in zip(self._arm_indices, target, velocity):
                    self._joints[index].set_drive_target(float(position))
                    self._joints[index].set_drive_velocity_target(float(speed))
                self._world.step_simulation(joint_forces={'robot': finger_forces})
                if detect_stall and hold.update(self._robot.get_qpos()[self._finger_indices],
                                                native, signs, self._has_bilateral_grasp):
                    finger_forces = self._configure_gripper_command(gripper, native)
                    detect_stall = False
            # Leave the endpoint installed for holds/checkpoints. No extra step.
            if compensated:
                for index, position in zip(self._arm_indices, arm_target):
                    self._joints[index].set_drive_target(float(position))
        self._arm_target = arm_target.copy()
        self._step_index += 1
        self._done = (self.config.max_episode_steps is not None and
                      self._step_index >= self.config.max_episode_steps)
        return arm_target, gripper, native

    def _has_bilateral_grasp(self):
        return has_bilateral_contact(self._scene.get_contacts(), self._hold_fingers,
                                     self._robot, self._sapien.physx, self._gripper_hold.min_impulse)

    def _configure_gripper_command(self, opening, native):
        """Select finger PD or apply inward force only at exact full closure."""
        force = None
        if opening == 0.0:
            force = self.config.gripper_close_force_n
            if force is None and self._gripper_hold.latched:
                force = self.config.gripper_hold_force_n
        applied = np.zeros(len(self._joints), dtype=float)
        for index, value, limit in zip(self._finger_indices, native, self._finger_force_limits):
            joint = self._joints[index]
            joint.set_drive_property(
                stiffness=0.0 if force is not None else self.config.gripper_stiffness,
                damping=0.0 if force is not None else self.config.damping,
                force_limit=limit, mode='force')
            joint.set_drive_target(float(value))
            joint.set_drive_velocity_target(0.0)
        if force is not None:
            # Endpoint calibration determines each joint's physical closing sign.
            applied[self._finger_indices] = -np.sign(self._gripper_map.span) * force
        return applied

    def _release_scene(self):
        self._observation_dirty = False
        self._pending_rgb = None
        self._observation = None
        self._cameras.clear()
        self._capture_workspaces.clear()
        self._recording_rgb_mode = None
        self._cuda_rgb = None
        self._links.clear()
        self._joints = []
        self._finger_force_limits = []
        self._hold_fingers = ()
        self._gripper_hold.clear()
        self._robot = None
        self._scene = None
        if self._world is not None:
            self._world.close()
            self._world = None

    def close(self):
        if not self._closed:
            self._closed = True
            self._release_scene()
