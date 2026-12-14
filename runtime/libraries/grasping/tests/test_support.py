"""Support estimation uses only observed local points, including unknown cases."""
import tomllib
from pathlib import Path

import numpy as np
import pytest

from roboeden_grasping.support import SupportOptions, estimate_support, local_background


@pytest.fixture
def options():
    config = Path(__file__).resolve().parents[2]/'config.toml'
    return SupportOptions.read(tomllib.loads(config.read_text())['grasping_support'])


@pytest.mark.parametrize('height', [-.2, .17, .83])
@pytest.mark.parametrize('slope', [0., .15])
def test_local_plane_with_noise_distant_floor_and_other_objects(options, height, slope):
    rng = np.random.default_rng(7)
    xy = rng.uniform(-.02, .02, (700, 2))
    target = np.c_[xy, height+.05+slope*xy[:, 0]]
    xy = rng.uniform(-.065, .065, (4000, 2))
    ring = (np.abs(xy) > .025).any(1)
    support = np.c_[xy[ring], height+slope*xy[ring, 0]+rng.normal(0, .0003, ring.sum())]
    # Far larger floor and elevated obstacle must not determine local bottom.
    distant = np.c_[rng.uniform(.2, 2., (8000, 2)), np.full(8000, height-.4)]
    high = np.c_[rng.uniform(-.07, .07, (1000, 2)), np.full(1000, height+.1)]
    outliers = rng.uniform([-.065, -.065, height-.2], [.065, .065, height+.02], (500, 3))
    selected = local_background(np.vstack([support, distant, high, outliers]), target, options)
    plane, info = estimate_support(selected, target, options)
    assert info['status'] == 'estimated'
    assert info['bottom_height_at_target_center_m'] == pytest.approx(height, abs=.001)
    expected = np.array([-slope, 0, 1.]);expected /= np.linalg.norm(expected)
    assert plane[:3] @ expected > .999
    assert info['inliers'] > 1000


def test_no_depth_or_small_one_sided_object_does_not_invent_support(options):
    target = np.array([[-.02, -.02, .3], [.02, .02, .35]]*10)
    for points in (np.empty((0, 3)), np.array([[.04, .04, .2]]*100)):
        plane, info = estimate_support(points, target, options)
        assert plane is None and info['status'] == 'insufficient_support'


def test_vertical_wall_is_not_a_support_plane(options):
    rng = np.random.default_rng(3)
    points = np.c_[np.full(1000, .04), rng.uniform(-.05, .05, 1000), rng.uniform(0, .3, 1000)]
    target = np.array([[-.02, -.02, .3], [.02, .02, .35]]*10)
    plane, _ = estimate_support(points, target, options)
    assert plane is None
