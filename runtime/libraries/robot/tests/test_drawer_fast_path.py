"""Check exact FR3 queries and native fallback on small and split drawer clouds."""
from pathlib import Path

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning.drawer import for_robot

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize('size', [0, 1, 64, 65, 257])
def test_static_drawer_cloud(size):
    robot = RobotRegistry(ROOT / 'runtime/resources/robots', robot_id='fr3_real').robot('fr3_real')
    planner = for_robot(robot)
    assert planner is not None
    q = robot.configuration([0., -.4, 0., -2.17, 0., 1.78, .55, .025, .025])
    assert planner.empty.validate(q[None])[0]
    spheres = np.asarray([(s.x, s.y, s.z, s.r) for s in planner.model.native.fk(q)])
    for offset in (0., 2.):
        pts = np.repeat((spheres[-1, :3] + offset)[None], size, axis=0)
        world = planner.prepare_context(pointcloud=pts, point_radius=.002)
        expected = size == 0 or offset > 0
        assert bool(world.states_valid(q[None])[0]) == expected
        assert bool(world.native_context.environment.validate(q[None])[0]) == expected
