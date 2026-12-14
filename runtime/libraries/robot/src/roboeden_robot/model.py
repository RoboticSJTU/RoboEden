"""Robot ownership, camera FK and observation-to-RGBD adaptation."""
from __future__ import annotations

import json
import copy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from .cameras import load_cameras, rigid

if TYPE_CHECKING:
    from .motion_planning import ObservedConfiguration


from .observation import ObservationContext as _ObservationSnapshot


@dataclass(frozen=True)
class _AttachmentSnapshot:
    spheres: np.ndarray
    T_eef_object: np.ndarray
    T_world_object: np.ndarray


class Robot:
    """One published model, its camera calibration and bound planning module."""

    @staticmethod
    def load_parameters(robot_configs=None, robot_id=None, *, camera_config=None):
        """Load owned metadata without native/GPU initialization; see robot-api.md."""
        from .parameters import load_parameters
        return load_parameters(robot_configs, robot_id, camera_config=camera_config)

    def get_parameters(self):
        """Return an independent copy of the parameters captured at construction."""
        return copy.deepcopy(self._parameters)

    def __init__(self, registry, spec, *, camera_config=None):
        from .motion_planning import MotionPlanning
        self.registry, self.spec = registry, spec
        self.robot_id = spec.robot_id
        self.joint_names = spec.joint_names
        self._parameters = self.load_parameters(spec.manifest.parent.parent, self.robot_id,
                                               camera_config=camera_config)
        profile = json.loads((spec.manifest.parent / 'robot_config.json').read_text())
        if camera_config is not None:
            profile['cameras'] = str(camera_config)
        cameras, initial, fingers = load_cameras(profile, spec.manifest.parent, self.robot_id)
        self.cameras = MappingProxyType(cameras)
        self.initial_base_pose = initial
        self._camera_base_link = profile['root_link']
        self._gripper_root_link = profile.get('gripper_root_link')
        self._gripper_names = fingers
        self.motion_planning = MotionPlanning(registry, spec)
        self._observation = None
        self._attachment = None
        self._vamp_environment = None

    @property
    def current_vamp_environment(self):
        """Last requested body-only VAMP environment, or None; never refreshes."""
        return self._vamp_environment

    def prepare_vamp_environment(self, *, context=None, point_radius=None,
                                 query_radius_range=None, config_path=None):
        """Lazily prepare the latest observation's body-filtered voxel CAPT."""
        from .vamp_environment import prepare
        return prepare(self, context=context, point_radius=point_radius,
                       query_radius_range=query_radius_range, config_path=config_path)

    def clear_vamp_environment(self):
        """Release Robot's base cache; already derived contexts stay independent."""
        with self.motion_planning._lock:
            self._vamp_environment = None

    @property
    def attachment(self):
        """Owned copy of the saved planning attachment, or None when cleared."""
        saved = self._attachment
        if saved is None:
            return None
        return {'spheres': saved.spheres.copy(), 'T_eef_object': saved.T_eef_object.copy()}

    def clear_attachment(self):
        """Forget the saved attachment without changing the observation."""
        self._attachment = None

    def visualize_attachment(self, voxels):
        """Plotly Figure: original world-frame voxels plus the saved capture pose."""
        saved = self._attachment
        if saved is None:
            raise RuntimeError('Generate an attachment with mask_to_attachment() before visualization')
        from .visualization import attachment_figure
        return attachment_figure(voxels, saved.spheres, saved.T_world_object)

    @property
    def limits(self):
        return self.motion_planning.limits

    def configuration(self, joints) -> np.ndarray:
        return self.motion_planning.configuration(joints)

    def configuration_from_observation(self, joints, *, reference_joints=None) -> ObservedConfiguration:
        """Preserve measurements and derive a separate legal planning reference."""
        return self.motion_planning.configuration_from_observation(joints, reference_joints=reference_joints)

    @property
    def observed_configuration(self) -> ObservedConfiguration:
        """Owned receipt for the latest successful observation_to_rgbd call."""
        if self._observation is None:
            raise RuntimeError('Call observation_to_rgbd before reading observed_configuration')
        saved = self._observation.configuration
        return type(saved)(saved.joint_names, saved.measured, saved.configuration,
                           saved.boundary_correction, saved.clamped_joint_names, saved.reference_source)

    def camera_poses(self, joints, *, T_world_root=None) -> dict[str, np.ndarray]:
        """CUDA FK for every configured camera; each output is (B,4,4)."""
        return self._camera_fk(joints, T_world_root=T_world_root)[0]

    def gripper_root_poses(self, joints=None, *, T_world_root=None) -> np.ndarray:
        """CUDA FK -> (B,4,4) T_world_gripper_root.

        With joints=None, use the latest observation_to_rgbd snapshot and its
        measured robot base pose. Otherwise follow camera_poses' batch contract.
        """
        measured_snapshot = joints is None
        if joints is None:
            if self._observation is None:
                raise RuntimeError('Call observation_to_rgbd or provide batched joints before gripper_root_poses')
            joints = self._observation.joints[None]
            if T_world_root is None:
                T_world_root = self._observation.T_world_root
        if not isinstance(self._gripper_root_link, str) or not self._gripper_root_link:
            raise ValueError('robot_config.json must declare gripper_root_link')
        values, base = self._world_fk_inputs(joints, T_world_root, measured=measured_snapshot)
        planning = self.motion_planning
        with planning._lock:
            gpu = planning._cuda_kinematics()
            with gpu.torch.no_grad():
                frames = gpu.transforms(values)
                index = int(gpu.chain.get_frame_indices(self._gripper_root_link)[0])
                roots = gpu.torch.as_tensor(base, device=gpu.device, dtype=gpu.torch.float64)
                return (roots @ frames[index].to(gpu.torch.float64)).cpu().numpy().copy()

    def _world_fk_inputs(self, joints, T_world_root, *, measured=False):
        if self.spec.root_link != self._camera_base_link:
            raise ValueError('World-frame link FK requires the full robot root model')
        planning = self.motion_planning
        if measured:
            values = np.asarray(joints, dtype=np.float64)
            if (values.ndim != 2 or values.shape[1] != len(self.joint_names)
                    or not np.isfinite(values).all()
                    or np.any(np.abs(values) > np.finfo(np.float32).max)):
                raise ValueError('Measured joints must be finite representable (B,D) states')
            values = np.ascontiguousarray(values, dtype=np.float32)
        else:
            values = planning._configurations(joints, 'joints')
        base = self.initial_base_pose if T_world_root is None else np.asarray(T_world_root)
        if base.ndim == 2:
            base = np.broadcast_to(rigid(base, 'T_world_root'), (len(values), 4, 4)).copy()
        elif base.shape == (len(values), 4, 4):
            base = np.array([rigid(T, 'T_world_root') for T in base]).reshape(-1, 4, 4)
        else:
            raise ValueError('T_world_root must be (4,4) or (B,4,4)')
        return values, base

    def _camera_fk(self, joints, *, T_world_root=None, measured=False):
        values, base = self._world_fk_inputs(joints, T_world_root, measured=measured)
        planning = self.motion_planning
        with planning._lock:
            gpu = planning._cuda_kinematics()
            torch = gpu.torch
            with torch.no_grad():
                transforms = gpu.transforms(values)
                roots = torch.as_tensor(base, device=gpu.device, dtype=torch.float64)
                result = {}
                for camera in self.cameras.values():
                    local = torch.tensor(camera.T_parent_camera.copy(), device=gpu.device, dtype=torch.float64)
                    if camera.parent_link == 'world':
                        posed = local.expand(len(values), -1, -1)
                    else:
                        index = int(gpu.chain.get_frame_indices(camera.parent_link)[0])
                        posed = roots @ transforms[index].to(torch.float64) @ local
                    result[camera.name] = posed.cpu().numpy().copy()
                return result, transforms[gpu.eef_index].cpu().numpy().copy()

    def observation_to_rgbd(self, observation, *, observation_id="", reference_joints=None):
        """Simulator bridge Observation -> calibrated pointcloud.RGBDImage list.

        Camera matrices are derived from the published mounts and current FK;
        observation image extras' camera poses and intrinsic matrices are unused.
        """
        from roboeden_pointcloud import RGBDImage
        if observation.robot_base_link != self.spec.root_link:
            raise ValueError('Observation base link does not match robot model')
        state = observation.robot_state
        names = tuple(state.joint_names)
        positions = np.asarray(state.joint_positions)
        fingers = np.asarray(state.gripper_joint_positions)
        if (len(names) != len(set(names)) or positions.shape != (len(names),)
                or fingers.shape != (len(self._gripper_names),)
                or set(names) & set(self._gripper_names)):
            raise ValueError('Invalid observed arm/finger joint mapping')
        joints = dict(zip(names, positions))
        joints.update(zip(self._gripper_names, fingers))
        observed = self.configuration_from_observation(joints, reference_joints=reference_joints)
        q = observed.measured
        poses, eef = self._camera_fk([q], T_world_root=observation.robot_base_pose_world, measured=True)
        result, used = [], set()
        for image in observation.images:
            if image.name in used or image.name not in self.cameras:
                raise ValueError('Duplicate or unconfigured observation camera')
            used.add(image.name)
            camera = self.cameras[image.name]
            rgb, depth = np.asarray(image.rgb), np.asarray(image.depth)
            if (depth.ndim != 2 or min(depth.shape) == 0 or not np.issubdtype(depth.dtype, np.floating)
                    or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8):
                raise ValueError('Observation requires aligned uint8 RGB and floating metre depth')
            height, width = depth.shape
            K = camera.K.copy()
            K[0] *= width / camera.width; K[1] *= height / camera.height
            offset = image.extras.get('pixel_center_offset', camera.pixel_center_offset)
            if isinstance(offset, bool) or not np.isscalar(offset) or not np.isfinite(offset) or not 0 <= offset <= 1:
                raise ValueError('Invalid observation pixel_center_offset')
            if image.extras.get('camera_axes', 'opencv') != 'opencv':
                raise ValueError('Observation camera axes must be OpenCV optical')
            result.append(RGBDImage(rgb, depth, K, poses[image.name][0], float(offset)))
        if not result:
            raise ValueError('Observation has no RGB-D images')
        # Publish one complete, owned snapshot only after every view validates.
        # Returned RGBD frames retain their existing input-aliasing contract.
        snapshots = {}
        for image, frame in zip(observation.images, result):
            arrays = [np.array(value, copy=True) for value in
                      (frame.rgb, frame.depth, frame.K, frame.T_world_camera)]
            for value in arrays:
                value.setflags(write=False)
            snapshots[image.name] = RGBDImage(*arrays, frame.pixel_center_offset)
        base = rigid(observation.robot_base_pose_world, 'robot_base_pose_world')
        q = q.copy()
        eef = eef[0].copy()
        q.setflags(write=False); base.setflags(write=False); eef.setflags(write=False)
        with self.motion_planning._lock:
            self._observation = _ObservationSnapshot(q, base, eef, MappingProxyType(snapshots), observed, str(observation_id), self)
        return result

    def mask_to_attachment(self, mask, camera_name, *, voxel_radius=None,
                           max_spheres=None, max_protrusion=None, max_uncovered_gap=None, point_radius=None,
                           config_path=None, context=None) -> dict:
        """Build a filled convex sphere envelope from the latest RGB-D snapshot.

        mask is an aligned boolean (H,W) image for camera_name in the latest
        successful observation_to_rgbd() call. Camera poses come from that
        observation's measured joints/base and published mounts, never truth.
        The returned mapping can be passed directly to motion planning.
        """
        from .attachments import from_mask
        snapshot = self._observation if context is None else context
        if snapshot is not None and snapshot.owner is not self:
            raise ValueError("Observation context belongs to another robot")
        if snapshot is None:
            raise RuntimeError('Call observation_to_rgbd() with a synchronized observation before mask_to_attachment()')
        if not isinstance(camera_name, str) or camera_name not in snapshot.images:
            raise ValueError('camera_name must identify a camera in the latest observation')
        frame = snapshot.images[camera_name]
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != frame.depth.shape:
            raise ValueError('mask must be a boolean image aligned with the observed camera depth')
        T_root_camera = np.linalg.inv(snapshot.T_world_root) @ frame.T_world_camera
        attachment = from_mask(mask, frame, T_root_camera, snapshot.T_root_eef,
                         voxel_radius=voxel_radius, max_spheres=max_spheres,
                         max_protrusion=max_protrusion, max_uncovered_gap=max_uncovered_gap,
                         point_radius=point_radius,
                         filter_extra_margin=self.motion_planning.self_filter_extra_margin_m,
                         config_path=config_path)
        balls, relative = attachment['spheres'].copy(), attachment['T_eef_object'].copy()
        world = snapshot.T_world_root @ snapshot.T_root_eef @ relative
        for array in (balls, relative, world):
            array.setflags(write=False)
        self._attachment = _AttachmentSnapshot(balls, relative, world)
        return attachment


    def capture_context(self, observation, *, observation_id='', reference_joints=None):
        """Capture owned RGB-D/state once; future captures do not alter this context."""
        self.observation_to_rgbd(observation, observation_id=observation_id, reference_joints=reference_joints)
        return self._observation

    def points_to_attachment(self, points, *, context=None, voxel_radius=None,
                             max_spheres=None, max_protrusion=None,
                             max_uncovered_gap=None, point_radius=None, config_path=None):
        """Bind an already body-filtered object cloud in robot-root coordinates.

        The caller associates points with one object in the given synchronized
        observation. Reuses mask_to_attachment's bounded convex sphere fit.
        Failure preserves the previously bound attachment.
        """
        from .attachments import from_points
        snapshot = self._observation if context is None else context
        if snapshot is None or snapshot.owner is not self:
            raise ValueError('A context from this robot is required')
        attachment = from_points(points, snapshot.T_root_eef, voxel_radius=voxel_radius,
            max_spheres=max_spheres, max_protrusion=max_protrusion,
            max_uncovered_gap=max_uncovered_gap, point_radius=point_radius,
            filter_extra_margin=self.motion_planning.self_filter_extra_margin_m,
            config_path=config_path)
        balls, relative = attachment['spheres'].copy(), attachment['T_eef_object'].copy()
        world = snapshot.T_world_root @ snapshot.T_root_eef @ relative
        for array in (balls, relative, world): array.setflags(write=False)
        self._attachment = _AttachmentSnapshot(balls, relative, world)
        return attachment

    def masks_to_attachment(self, masks_by_camera, *, context=None, **options):
        """Union native per-view envelopes in one EEF frame; no identity inference."""
        from .attachments import merge_attachments
        snapshot = self._observation if context is None else context
        if snapshot is None or snapshot.owner is not self: raise ValueError('A context from this robot is required')
        previous = self._attachment
        try:
            parts = [self.mask_to_attachment(mask, camera, context=snapshot, **options)
                     for camera, mask in masks_by_camera.items()]
            merged = merge_attachments(parts)
            balls=merged['spheres'].copy();relative=merged['T_eef_object'].copy()
            world=snapshot.T_world_root @ snapshot.T_root_eef
            for array in (balls,relative,world):array.setflags(write=False)
            self._attachment=_AttachmentSnapshot(balls,relative,world)
            return merged
        except Exception:
            self._attachment=previous
            raise
