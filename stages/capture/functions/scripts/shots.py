"""Agent-directed camera geometry and frame selections. No view scoring or motion templates."""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation


def vector(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError('Expected a finite world XYZ vector')
    return v


def direction(value):
    v = vector(value)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('A viewing direction cannot be zero')
    return v / norm


def aimed_rotation(previous, forward, level_horizon=True):
    """Keep image-right in the tabletop plane; at vertical incidence preserve roll."""
    z = direction(forward)
    right = np.cross(z, [0., 0., 1.])  # OpenCV right/down/forward in a Z-up world.
    if level_horizon and np.linalg.norm(right) > 1e-8:
        x = direction(right)
        return np.column_stack((x, np.cross(z, x), z))
    old = previous[:, 2]
    axis = np.cross(old, z)
    sine = np.linalg.norm(axis)
    cosine = np.clip(old @ z, -1, 1)
    if sine < 1e-12:
        return previous.copy() if cosine > 0 else Rotation.from_rotvec(math.pi * previous[:, 1]).as_matrix() @ previous
    return Rotation.from_rotvec(axis / sine * math.atan2(sine, cosine)).as_matrix() @ previous


def box_pose(start, center, look_direction_world, distance_m, level_horizon=True):
    ray = center - start[:3, 3]
    z = direction(ray if look_direction_world is None else look_direction_world)
    distance = np.linalg.norm(ray) if distance_m is None else distance_m
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('Camera-to-target distance must be positive and finite')
    goal = start.copy()
    goal[:3, :3] = aimed_rotation(start[:3, :3], z, level_horizon)
    goal[:3, 3] = center - distance * z
    return goal


def upright_angles(r):
    """Read pointing direction; use image-right for heading when looking vertically."""
    horizontal = np.linalg.norm(r[:2, 2])
    yaw = math.atan2(r[1, 2], r[0, 2]) if horizontal > 1e-8 else math.atan2(r[0, 0], -r[1, 0])
    return np.array([yaw, math.atan2(r[2, 2], horizontal)])


def track_targets(start, waypoints, spacing):
    """World offsets accumulate from the previous waypoint, not the initial eye."""
    if not waypoints:
        raise ValueError('Specify at least one relative waypoint')
    previous = start
    pieces = []
    for point in waypoints:
        if not isinstance(point, dict) or set(point) - {'offset_world_m', 'direction_world', 'distance_m', 'look_direction_world'}:
            raise ValueError('Unknown camera waypoint fields')
        if 'offset_world_m' in point:
            if 'direction_world' in point or 'distance_m' in point:
                raise ValueError('Specify displacement or direction/distance, not both')
            offset = vector(point['offset_world_m'])
        else:
            distance = point.get('distance_m')
            if not isinstance(distance, (float, int)) or not np.isfinite(distance) or distance < 0:
                raise ValueError('Specify a nonnegative distance_m with direction_world')
            offset = distance * direction(point.get('direction_world'))
        goal = previous.copy()
        goal[:3, 3] += offset
        reaim = point.get('look_direction_world') is not None
        if reaim:
            goal[:3, :3] = aimed_rotation(previous[:3, :3], point['look_direction_world'])
        rotations = Rotation.from_matrix([previous[:3, :3], goal[:3, :3]])
        angle = (rotations[0].inv() * rotations[1]).magnitude()
        # Numerical sampling resolution, not a required displacement or viewing angle.
        n = max(1, math.ceil(np.linalg.norm(offset) / spacing), math.ceil(angle / math.radians(3)))
        u = np.arange(1, n + 1) / n
        poses = np.tile(np.eye(4), (n, 1, 1))
        poses[:, :3, 3] = previous[:3, 3] + u[:, None] * offset
        if not reaim:
            poses[:, :3, :3] = previous[:3, :3]
        else:
            # Quaternion interpolation between two upright endpoints can roll the image mid-leg.
            angles = upright_angles(previous)
            delta = upright_angles(goal) - angles
            delta[0] = math.remainder(delta[0], 2*math.pi)
            yaw, pitch = (angles + u[:, None]*delta).T
            x = np.column_stack((np.sin(yaw), -np.cos(yaw), np.zeros_like(u)))
            z = np.column_stack((np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)))
            y = np.cross(z, x)
            # Remove any existing roll gradually from the actual starting orientation.
            right0 = np.array([math.sin(angles[0]), -math.cos(angles[0]), 0.])
            roll0 = math.atan2(previous[:3,0] @ np.cross(previous[:3,2],right0), previous[:3,0] @ right0)
            roll = (1-u[:,None])*roll0
            poses[:, :3, :3] = np.stack((x*np.cos(roll)+y*np.sin(roll),
                                         y*np.cos(roll)-x*np.sin(roll), z), axis=-1)
        pieces.append(poses)
        previous = goal
    poses = np.concatenate(pieces)
    if np.allclose(poses, start, rtol=0, atol=1e-12):
        raise ValueError('Specify a local camera movement, not a stationary hold')
    return poses


def ik_seeds(q, limits, count):
    """One batched solve: current branch, local perturbations, and full-range alternatives."""
    if type(count) is not int or count < 1:
        raise ValueError('ik_retries must be a positive solver batch size')
    low, high = np.asarray(limits).T
    samples = np.random.default_rng(0).uniform(low, high, (count, len(q)))
    local = count // 2
    samples[:local] = q + .15 * (samples[:local] - q)
    samples[0] = q
    return np.clip(samples, low, high)


def select_clips(shots, model_frames, trims, objects, *, tracks, frames, wrist):
    """Check inventory coverage and retained source IDs, never image quality."""
    clips = deepcopy(shots)
    if not set(model_frames) <= set(objects):
        raise ValueError('Model image references an unknown inventory object')
    missing = sorted(set(objects) - set(model_frames))
    if missing:
        raise ValueError('Missing modeling video references for inventory objects: ' + ', '.join(missing))
    if set(trims) - {s['segment_id'] for s in shots}:
        raise ValueError('Unknown segment in keep_ranges')
    for clip in clips:
        key = clip['segment_id']
        low, high = clip['keep_ranges'][0]
        # Only calibration, completed track trajectories and fixed demonstrations are deliverables.
        setup = key != 'initial' and key not in tracks and clip['kind'] != 'articulation'
        ranges = trims.get(key, [] if setup else [[low, high]])
        if setup and ranges:
            raise ValueError(f'{key}: positioning footage is for review; record a track_camera trajectory')
        end = low
        for pair in ranges:
            if (not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair)
                    or not end <= pair[0] < pair[1] <= high):
                raise ValueError('Invalid source range for ' + key)
            a,b = pair
            if key != 'initial' and b-a < 2:
                raise ValueError(f'{key}: retain a continuous video interval, not an isolated frame')
            if key in tracks:
                first = frames[a]['T_world_camera'][wrist]
                if not any(not np.array_equal(frames[i]['T_world_camera'][wrist], first) for i in range(a+1,b)):
                    raise ValueError(f'{key}: retained interval contains no measured camera movement')
            end = b
        clip['keep_ranges'] = ranges
    clips = [s for s in clips if s['keep_ranges']]
    if not clips or clips[0]['keep_ranges'][0][0] != 0:
        raise ValueError('Keep initial calibration frame 0')
    videos = [s for s in clips if s['segment_id'] in tracks]
    if not any(s['kind'] == 'overview' for s in videos):
        raise ValueError('Record and retain a track_camera overview video; calibration is not an overview video')
    for obj, frame in model_frames.items():
        clip = next((s for s in videos if obj in s['object_ids'] and type(frame) is int
                     and any(a <= frame < b for a, b in s['keep_ranges'])), None)
        if clip is None:
            raise ValueError(f'{obj}: reference must be inside a retained track_camera video labeled for this object')
        clip.setdefault('reconstruction_evidence', {})[obj] = [dict(source_frame_id=frame)]
        if 'object_observation' not in clip['purposes']:
            clip['purposes'].append('object_observation')
    return clips
