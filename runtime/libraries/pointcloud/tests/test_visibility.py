"""Camera visibility contract, including occlusion boundaries and batch isolation."""

import numpy as np
import pytest

from roboeden_pointcloud import _visibility as visibility

CAMERA = dict(
    depth_range_m=(0.25, 2.0),
    width=100,
    height=100,
    K=np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1.0]]),
)
EMPTY = np.empty((0, 3))


def evaluate(points, obstacles=EMPTY, camera=CAMERA, margin=0.0):
    return visibility.evaluate_view(
        np.eye(4), np.asarray(points), obstacles, camera, depth_margin_m=margin
    )


def test_inclusive_depth_and_image_edges():
    pts = [[-0.25, 0, 0.5], [0, 0.875, 1.75], [0, 0, 1.76], [-0.26, 0, 0.5]]
    ok, why, distance, coverage = evaluate(pts, margin=0.25)
    assert (ok, why, coverage) == (True, "eligible", 0.5)
    assert distance == np.linalg.norm(pts[0])


@pytest.mark.parametrize(
    "point,reason",
    [
        ([0, 0, 0.24], "depth_range"),
        ([0, 0, 2.1], "depth_range"),
        ([0.50001, 0, 1], "field_of_view"),
    ],
)
def test_rejected_views(point, reason):
    assert evaluate([point])[:2] == (False, reason)


def test_no_interval_and_bad_margin():
    assert evaluate([[0, 0, 1]], camera={}) == (False, "no_usable_depth_interval", 1.0, 0.0)
    assert evaluate([[0, 0, 1]], margin=1.0)[1] == "no_usable_depth_interval"
    for margin in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="depth margin"):
            evaluate([[0, 0, 1]], margin=margin)


@pytest.mark.parametrize(
    "distance,visible",
    [(np.nextafter(0.012, 0), False), (0.012, True), (np.nextafter(0.012, 1), True)],
)
def test_occlusion_is_strict(distance, visible):
    result = evaluate([[0.0, 0.0, 1.0]], np.array([[distance, 0.0, 0.1]]))
    assert result == (visible, "eligible" if visible else "known_occlusion", 1.0, float(visible))


def test_partial_coverage():
    # The left ray hits the only obstacle at its first sample. The third point is off screen.
    result = evaluate(
        [[-0.4, 0.0, 1.0], [0.4, 0.0, 1.0], [0.7, 0.0, 1.0]], np.array([[-0.04, 0.0, 0.1]])
    )
    assert result[0] and result[-1] == 1 / 3


def test_lazy_index_is_shared_only_within_an_observation(monkeypatch):
    original = visibility.cKDTree
    builds = []

    def build(data):
        builds.append(len(data))
        return original(data)

    monkeypatch.setattr(visibility, "cKDTree", build)
    target = np.array([[0.0, 0.0, 1.0]])
    screen = visibility.ViewScreen(target, np.array([[0.0, 0.0, 0.1]]), CAMERA, 0.0)
    missed = np.eye(4)
    missed[2, 3] = 2.0
    assert list(screen.evaluate([])) == []
    assert list(screen.evaluate([missed])) == [("depth_range", 0.0)]
    assert not builds
    poses = [np.eye(4), missed] * 150
    assert (
        list(screen.evaluate(iter(poses))) == [("known_occlusion", 0.0), ("depth_range", 0.0)] * 150
    )
    assert list(screen.evaluate([np.eye(4)])) == [("known_occlusion", 0.0)]
    assert builds == [1]
    assert evaluate(target, np.array([[0.0, 1.0, 1.0]]))[-1] == 1.0
    assert builds == [1, 1]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_variable_ray_counts_across_chunks(dtype):
    rng = np.random.default_rng(17)
    target = rng.uniform([-0.7, -0.7, 0.2], [0.7, 0.7, 1.5], (71, 3)).astype(dtype)
    obstacles = (target * 0.1).astype(dtype)
    poses = np.repeat(np.eye(4, dtype=dtype)[None], 261, axis=0)
    poses[:, :3, 3] = rng.uniform(-0.5, 0.5, (len(poses), 3))
    screen = visibility.ViewScreen(target, obstacles, CAMERA, 0.1)
    singles = [next(screen.evaluate([p])) for p in poses]
    assert list(screen.evaluate(poses)) == singles
