"""Robot-configured U outline; independent of URDF, meshes, FK and spheres."""
from numbers import Real
import numpy as np


def depth_segments(sweep):
    """Three root-frame lines: left finger, right finger, rear bridge (metres).

    Read existing extents_open (width, height, depth), offset_open (root-frame
    sweep center), and fingertip_depth from the robot's gripper descriptor.
    These are an outline depth cap, not a volume collision model.
    """
    if not isinstance(sweep, dict) or not {'extents_open', 'offset_open', 'fingertip_depth'} <= sweep.keys():
        raise ValueError('gripper sweep requires extents_open, offset_open and fingertip_depth')
    for name in ('extents_open', 'offset_open'):
        values = sweep[name]
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) for v in values)):
            raise ValueError(f'sweep.{name} must contain three finite metre values')
    if any(v <= 0 for v in sweep['extents_open']):
        raise ValueError('sweep.extents_open must be positive')
    tip = sweep['fingertip_depth']
    if isinstance(tip, bool) or not isinstance(tip, Real) or not np.isfinite(tip):
        raise ValueError('sweep.fingertip_depth must be finite')
    width, _, depth = sweep['extents_open']
    x, y, center_z = sweep['offset_open']
    if not np.isclose(center_z+depth/2, tip, atol=1e-6, rtol=0):
        raise ValueError('sweep offset/depth and fingertip_depth disagree')
    half = width/2; rear = tip-depth
    return np.array([[[x-half, y, rear], [x-half, y, tip]],
                     [[x+half, y, rear], [x+half, y, tip]],
                     [[x-half, y, rear], [x+half, y, rear]]], dtype=np.float32)
