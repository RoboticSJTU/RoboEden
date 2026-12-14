"""Independent voxel resolution and real VAMP point-radius boundaries."""
from pathlib import Path

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning.config import get_point_radius
from roboeden_pointcloud import get_voxel_radius


def test_independent_defaults_and_reloaded_config_control_real_collision(tmp_path):
    robot = RobotRegistry(Path(__file__).resolve().parents[4]/'runtime/resources/robots').robot('fr3_real').motion_planning
    q = robot.configuration(robot.limits.mean(axis=1))
    balls = np.array([[s.x, s.y, s.z, s.r] for s in robot.native.fk(q)])
    ball = balls[np.argmax(balls[:, 0]+balls[:, 3])]
    points = [ball[:3]+[ball[3]+.003, 0, 0]]
    assert get_voxel_radius() == .005
    assert get_point_radius() == .002
    assert robot.validate(q, pointcloud=points)
    assert not robot.validate(q, pointcloud=points, point_radius=.005)
    config = tmp_path/'config.toml'
    config.write_text('schema_version=1\n[pointcloud]\nvoxel_radius_m=0.02\n[motion_planning]\npoint_radius_m=0.002\n')
    assert get_voxel_radius(config) == .02
    assert robot.validate(q, pointcloud=points, config_path=config)
    config.write_text('schema_version=1\n[pointcloud]\nvoxel_radius_m=0.001\n[motion_planning]\npoint_radius_m=0.006\n')
    assert not robot.validate(q, pointcloud=points, config_path=config)
    assert robot.validate(q, pointcloud=points, point_radius=.001, config_path=config)
    for invalid in [True, '0.005', -1, np.nan]:
        with pytest.raises(ValueError):
            robot.validate(q, pointcloud=points, point_radius=invalid)
    for text in ['schema_version=true', 'schema_version=1', 'schema_version=1\n[motion_planning]\npoint_radius_m=-1']:
        config.write_text(text)
        with pytest.raises(ValueError):
            get_point_radius(config)
