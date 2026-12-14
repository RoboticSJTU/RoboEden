"""Exercise fast and fallback projection and parallel nearest-neighbour semantics."""
from types import SimpleNamespace

import numpy as np
import pytest
from roboeden_action_tools import box_perception, perception
from roboeden_pointcloud import _roi


def frame(depth, offset, dtype=float):
    return SimpleNamespace(depth=depth, T_world_camera=np.eye(4, dtype=dtype),
                           K=np.array([[240., 0., 120.], [0., 250., 100.], [0., 0., 1.]], dtype=dtype),
                           pixel_center_offset=offset)


@pytest.mark.parametrize("offset", [0., .5, 1.])
@pytest.mark.parametrize("dtype", [float, np.float32])
def test_projection(monkeypatch, offset, dtype):
    rng = np.random.default_rng(23)
    depth = rng.uniform(.05, 4., (233, 337)).astype("f")[:, ::-1]
    depth[::9, :4] = [0, -2, np.nan, np.inf]
    mask = (rng.random(depth.shape) > .18)[:, ::-1]
    f, h = frame(depth, offset, dtype), frame(depth, offset, dtype)
    h.T_world_camera[:3, 3] = [.01, -.02, .3]
    h.T_world_camera[:2, :2] = [[.8, -.6], [.6, .8]]
    h.K[0, 2] += 13
    bounds = [.14321, .05, .7, .8721]
    actual = _roi.project_mask(f, mask, h, bounds)
    assert actual is not None
    monkeypatch.setattr(_roi, "_load", lambda: None)
    ref = perception.mask_in_hint(f, mask, h, bounds)
    np.testing.assert_array_equal(actual, ref)


def test_fallback():
    d = np.ones((256, 256), "f")
    f = frame(d, 0.)
    mask = d > 0
    bounds = [.25, .25, .75, .75]
    assert _roi.project_mask(f, mask, f, bounds) is None
    assert perception.mask_in_hint(f, mask, f, bounds)[100, 100]
    h = frame(d, 0.)
    h.T_world_camera[2, 3] = 1.
    assert _roi.project_mask(f, mask, h, bounds) is None
    assert not perception.mask_in_hint(f, mask, h, bounds).any()
    assert _roi.project_mask(frame(d.astype(float), 0.), mask, h, bounds) is None
    assert _roi.project_mask(f, mask.astype("i"), h, bounds) is None
    assert _roi.project_mask(f, mask[:-1], h, bounds) is None
    h.K[2, 1] = .01
    assert _roi.project_mask(f, mask, h, bounds) is None


def test_query_ties(monkeypatch):
    f = frame(np.ones((200, 200), "f"), .5)
    s = SimpleNamespace(images={"a": f}, T_world_root=np.eye(4))
    eligible = {"a": f.depth > 0}
    _, points = perception.mask_world_points(f, eligible["a"])
    cloud = np.repeat(points[::3], 2, axis=0)
    indices = np.arange(0, len(cloud), 2)
    masks = box_perception.geometry_masks(s, cloud, indices, eligible)
    monkeypatch.setattr(box_perception, "_workers", lambda size: 1)
    ref = box_perception.geometry_masks(s, cloud, indices, eligible)
    np.testing.assert_array_equal(masks["a"], ref["a"])
