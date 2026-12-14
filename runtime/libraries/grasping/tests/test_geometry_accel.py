"""Check the optional FP64 sweep, local lift and support filters against CPU/Torch."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboeden_grasping import collision, geometry_cuda, pose_clearance, support


def test_percentile_at_threshold():
    rng = np.random.default_rng(151)
    for n in [1023, 1024, 1025, 4096, 4097, 10001]:
        target = rng.normal(size=(n, 3)).astype('f')
        normals = rng.normal(size=(41, 3))
        heights = target @ normals.T
        offsets = -np.quantile(heights, .02, axis=0)
        for bound in [-1.e-12, 0., 1.e-12]:
            expected = np.quantile(heights + offsets, .02, axis=0) >= bound
            np.testing.assert_array_equal(support._supported(target,normals,offsets,bound), expected)


@pytest.fixture
def cuda():
    import torch
    if not geometry_cuda.enabled(torch):
        pytest.skip('Requires the optional geometry build on SM 8.9')


@pytest.mark.parametrize('seed', range(10))
def test_sweep(cuda, seed, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    lib = collision.load_library(root/'runtime/resources/robots/fr3_real/grasping_native')
    rng = np.random.default_rng(seed)
    poses = np.tile(np.eye(4, dtype='f'), (137, 1, 1))
    poses[1:, :3, :3] = Rotation.random(136, random_state=rng).as_matrix()
    poses[1:, :3, 3] = rng.uniform(-.15, .15, (136, 3))
    points = rng.uniform(-.1, .1, (2049, 3)).astype('f')
    balls = rng.uniform(-.03, .03, (119, 4)).astype('f')
    balls[:, 3] = rng.uniform(.001,.009,len(balls))
    balls[0] = [0, 0, 0, .004]
    points[:2] = [.004, 0, -.2]
    segments = np.array([[[-.03,0,0],[-.03,0,.06]],[[.03,0,0],[.03,0,.06]],
                         [[-.03,0,0],[.03,0,0]]],dtype='f')
    pad = .002 if seed%2 else 0.
    args = (poses, segments, balls, points, pad)
    actual = geometry_cuda.depth(*args)
    assert actual is not None
    monkeypatch.setattr(geometry_cuda,'depth',lambda *a: None)
    reference = collision.bounded_depths(lib, *args, epsilon=0.)
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize('steps', [1, 2, 8, 64])
@pytest.mark.parametrize('chunk', [7, 64, 131])
def test_lift(cuda, steps, chunk, monkeypatch):
    rng = np.random.default_rng(steps*chunk)
    poses = np.tile(np.eye(4,dtype='f'), (133,1,1))
    poses[1:, :3, :3] = Rotation.random(132,random_state=rng).as_matrix()
    poses[:, :3, 3] = rng.uniform(-.035,.035,(133,3))
    balls = rng.uniform(-.025,.025,(19,4)).astype('f')
    balls[:, 3] = rng.uniform(.001,.005,len(balls))
    cloud = rng.uniform(-.07,.07,(736,3)).astype('f')
    cloud[::7] += [8., -8., 0.]
    cloud[:4] = cloud[5]
    up = np.array([0.,0.,1.] if chunk==64 else [.6,0.,.8], dtype='f')
    args = poses, balls, cloud, up, .002, .0003, .03
    kw = dict(pose_chunk=chunk,point_chunk=121,max_iterations=steps,epsilon=1.e-5)
    actual = pose_clearance.lift_poses(*args, **kw)
    monkeypatch.setattr(geometry_cuda,'lift',lambda *a: None)
    ref = pose_clearance.lift_poses(*args, **kw)
    for a,b in zip(actual,ref):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('limit,steps', [(.03, 1), (.03, 2), (.015, 64), (.03, 64)])
def test_connected_intervals_and_remote_ceiling(cuda, monkeypatch, limit, steps):
    poses = np.tile(np.eye(4, dtype='f'), (129, 1, 1))
    poses[:, 2, 3] = .008
    poses[1::3, 0, 3] = .125
    poses[2::3, 0, 3] = -.125
    cloud = np.array([[0,0,0], [0,0,.021], [.125,0,0], [.125,0,.04],
                      [-.125,0,0], [-.125,0,0], [8.,0,.01]], dtype='f')
    args = poses, np.array([[0,0,0,.01]],dtype='f'), cloud, [0.,0.,1.], .002, .0003, limit
    kw = dict(pose_chunk=64, point_chunk=2, max_iterations=steps, epsilon=.00001)
    accelerated = pose_clearance.lift_poses(*args,**kw)
    monkeypatch.setattr(geometry_cuda,'_library',lambda: None)
    reference = pose_clearance.lift_poses(*args,**kw)
    for actual,expected in zip(accelerated,reference):
        np.testing.assert_array_equal(actual,expected)
    assert accelerated[2][0] == (limit > .025 and steps >= 2)
    assert accelerated[2][1:].reshape(-1)[:2].all()


def test_unavailable_extension(monkeypatch):
    import torch
    monkeypatch.setattr(geometry_cuda,'_library',lambda: None)
    assert not geometry_cuda.enabled(torch)
    pose = np.eye(4,dtype='f')[None].repeat(65,axis=0)
    cloud = np.zeros((257,3),dtype='f')
    single = np.array([[0,0,0,.01]],dtype='f')
    assert geometry_cuda.depth(pose,np.zeros((3,2,3),dtype='f'),single,cloud,.002) is None
    _, distances, passed = pose_clearance.lift_poses(
        pose,single,cloud,[0,0,1],.002,.0003,.03,
        pose_chunk=64,point_chunk=64,max_iterations=2,epsilon=.00001)
    assert passed.all()
    np.testing.assert_allclose(distances,.01231,atol=2.e-7)
