"""Read only camera intrinsics; never consume stored camera/robot poses."""
import json

import numpy as np

from roboeden_robot.cameras import _intrinsics
from roboeden_robot.config import local_path


def calibrated_image(directory, camera_name, rgb, depth, pose, *, camera_config=None):
    from roboeden_pointcloud import RGBDImage
    if not isinstance(camera_name, str) or not camera_name:
        raise ValueError('camera_name must be a nonempty string')
    profile = json.loads((directory/'robot_config.json').read_text())
    calibration = json.loads(local_path(profile['cameras'] if camera_config is None else camera_config,
                                        directory).read_text())
    if calibration.get('schema_version') != 2 or calibration.get('robot') != profile['robot_id']:
        raise ValueError('Camera schema/robot identity mismatch')
    entries = [c for c in calibration['cameras'] if c['name'] == camera_name]
    if len(entries) != 1:
        raise ValueError(f'Expected exactly one configured camera named {camera_name}')
    K, width, height, offset = _intrinsics(entries[0]['intrinsics'])
    depth = np.asarray(depth)
    rgb = np.asarray(rgb)
    if (depth.ndim != 2 or not np.issubdtype(depth.dtype, np.floating) or not all(depth.shape)
            or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8):
        raise ValueError('Expected aligned floating depth (H,W) and uint8 RGB (H,W,3)')
    K[0] *= depth.shape[1]/width
    K[1] *= depth.shape[0]/height
    return RGBDImage(rgb, depth, K, pose, offset)
