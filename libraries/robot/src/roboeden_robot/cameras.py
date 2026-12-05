"""Published optical camera calibration, independent of simulator truth."""
from dataclasses import dataclass
import json
import xml.etree.ElementTree as ET

import numpy as np

from .config import local_path


def rigid(value, name):
    T = np.array(value, dtype=np.float64, copy=True)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5, rtol=0)):
        raise ValueError(f'{name} must be a finite rigid 4 x 4 transform')
    return T


@dataclass(frozen=True)
class CameraConfig:
    name: str
    parent_link: str
    width: int
    height: int
    K: np.ndarray
    T_parent_camera: np.ndarray
    pixel_center_offset: float
    depth_range_m: tuple[float, float] | None = None


def depth_ranges(profile, camera_names):
    """Validate optional per-camera optical-Z ranges, in meters, inclusive."""
    values = profile.get('camera_depth_ranges_m', {})
    if not isinstance(values, dict) or set(values) - set(camera_names):
        raise ValueError('camera_depth_ranges_m must map known camera names to ranges')
    result = {}
    for name, value in values.items():
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
                or not np.isfinite(value).all() or not 0 < value[0] < value[1]):
            raise ValueError(f'Invalid camera_depth_ranges_m for {name}: require 0 < min < max')
        result[name] = tuple(map(float, value))
    return result


def _intrinsics(intr):
    """Validate the optical calibration without loading robot kinematics."""
    if intr.get('model') != 'pinhole' or intr.get('distortion_model', 'none') != 'none':
        raise ValueError('Only undistorted pinhole cameras are supported')
    if np.any(np.asarray(intr.get('distortion_coefficients', [0]), dtype=float) != 0):
        raise ValueError('Nonzero camera distortion is unsupported')
    K = np.array(intr['K'], dtype=float, copy=True)
    width, height = intr['width'], intr['height']
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1], atol=1e-8, rtol=0) or abs(np.linalg.det(K)) < 1e-15):
        raise ValueError('Invalid camera intrinsics or resolution')
    offset = intr.get('pixel_center_offset', .5)
    if isinstance(offset, bool) or not np.isscalar(offset) or not np.isfinite(offset) or not 0 <= offset <= 1:
        raise ValueError('Invalid pixel_center_offset')
    return K, width, height, float(offset)


def load_cameras(profile, directory, robot_id):
    if 'cameras' not in profile:
        raise ValueError('robot_config.json must declare its cameras file')
    path = local_path(profile['cameras'], directory)
    data = json.loads(path.read_text())
    if data.get('schema_version') != 2 or data.get('robot') != robot_id:
        raise ValueError('Camera schema/robot identity mismatch')
    if data.get('base_link') != profile['root_link']:
        raise ValueError('Camera base_link does not match robot root_link')
    links = {node.attrib['name'] for node in ET.parse(local_path(profile['source_urdf'], directory)).getroot().findall('link')}
    ranges = depth_ranges(profile, [entry['name'] for entry in data['cameras']])
    cameras = {}
    for entry in data['cameras']:
        name, parent = entry['name'], entry['parent_link']
        if not isinstance(name, str) or not name or name in cameras:
            raise ValueError('Camera names must be unique nonempty strings')
        if parent != 'world' and parent not in links:
            raise ValueError(f'Unknown camera parent link: {parent}')
        K, width, height, offset = _intrinsics(entry['intrinsics'])
        T = rigid(entry['extrinsics']['T_parent_camera'], 'T_parent_camera')
        K.setflags(write=False); T.setflags(write=False)
        cameras[name] = CameraConfig(name, parent, width, height, K, T, float(offset), ranges.get(name))
    if not cameras:
        raise ValueError('Camera configuration must contain at least one camera')
    return cameras, rigid(data['initial_robot_base_pose_world'], 'initial_robot_base_pose_world'), tuple(data['gripper_joint_names'])
