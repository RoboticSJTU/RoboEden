"""Local batch adjustment against finite and irregular occupied point geometry."""
import numpy as np
import pytest

from roboeden_grasping.pose_clearance import lift_poses
from roboeden_grasping.collision import SphereEnvironment, load_library
from .test_generator import ROOT


def translate(centers):
    poses = np.tile(np.eye(4, dtype=np.float32), (len(centers), 1, 1))
    poses[:, :3, 3] = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    return poses


def adjust(poses, spheres, points, up=(0, 0, 1), limit=.03):
    return lift_poses(poses, np.asarray(spheres, np.float32), np.asarray(points, np.float32).reshape(-1, 3),
                      np.asarray(up, np.float32), .002, .0003, limit, pose_chunk=64, point_chunk=2048, max_iterations=64, epsilon=1e-5)


def test_first_clear_interval_does_not_jump_over_a_disjoint_ceiling():
    poses = translate([[0, 0, .008]])
    moved, lift, valid = adjust(poses, [[0, 0, 0, .01]], [[0, 0, 0], [0, 0, .04]])
    assert valid.all()
    np.testing.assert_allclose(lift, [.00431], atol=2e-7)
    np.testing.assert_allclose(moved[0, :3, 3], [0, 0, .01231], atol=2e-7)
    np.testing.assert_array_equal(poses, translate([[0, 0, .008]]))


def test_connected_collision_intervals_and_limit_failure():
    poses = translate([[0, 0, .008]])
    cloud = [[0, 0, 0], [0, 0, .02]]
    _, lift, valid = adjust(poses, [[0, 0, 0, .01]], cloud)
    assert valid.all()
    np.testing.assert_allclose(lift, [.02431], atol=2e-7)
    _, lift, valid = adjust(poses, [[0, 0, 0, .01]], cloud, limit=.015)
    assert not valid.any()
    np.testing.assert_allclose(lift, [.015])


def test_remote_points_and_other_pose_heights_do_not_raise_local_support():
    poses = translate([[-.05, 0, .008], [.05, 0, .008], [.2, 0, .008]])
    cloud = np.array([[-.05, 0, 0], [.05, 0, .006]], np.float32)
    moved, lift, valid = adjust(poses, [[0, 0, 0, .01]], cloud)
    np.testing.assert_allclose(lift, [.00431, .01031, 0], atol=2e-7)
    remote = np.column_stack([np.linspace(2, 3, 2000), np.zeros(2000), np.full(2000, .005)])
    other, other_lift, other_valid = adjust(poses, [[0, 0, 0, .01]], np.vstack([cloud, remote]))
    np.testing.assert_allclose(other, moved, atol=2e-6)
    np.testing.assert_allclose(other_lift, lift, atol=2e-6)
    np.testing.assert_array_equal(other_valid, valid)


def test_irregular_surface_batch_matches_dense_geometry_and_native_vamp():
    x, y = np.meshgrid(np.linspace(-.12, .12, 90), np.linspace(-.06, .06, 45))
    z = .003*np.sin(x*45)+.004*(x > .025)+.02*y
    cloud = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
    centers = np.column_stack([np.linspace(-.09, .09, 83), np.zeros(83), np.full(83, .006)])
    poses = translate(centers)
    spheres = np.array([[-.012, 0, 0, .007], [.012, 0, 0, .008]], np.float32)
    moved, lift, valid = adjust(poses, spheres, cloud)
    assert valid.all() and (lift > 0).all() and np.ptp(lift) > .004
    np.testing.assert_array_equal(moved[:, :3, :3], poses[:, :3, :3])
    np.testing.assert_array_equal(moved[:, :2, 3], poses[:, :2, 3])
    sets = np.broadcast_to(spheres, (len(poses), *spheres.shape)).copy()
    sets[:, :, :3] += moved[:, None, :3, 3]
    # Independent dense float64 distance check, including the 0.3 mm margin.
    delta = sets[:, :, None, :3].astype(float)-cloud[None, None].astype(float)
    distances = np.linalg.norm(delta, axis=-1)
    assert (distances > spheres[None, :, None, 3]+.0023-1e-7).all()
    library = load_library(ROOT/'runtime/resources/robots/fr3_real/grasping_native')
    with SphereEnvironment(library, cloud, spheres[:, 3], .002) as env:
        assert env.check(sets).all()
    order = np.random.default_rng(4).permutation(len(poses))
    reordered, shifts, ok = adjust(poses[order], spheres, cloud)
    np.testing.assert_allclose(reordered, moved[order], atol=3e-7)
    np.testing.assert_allclose(shifts, lift[order], atol=3e-7)
    assert ok.all()


def test_reference_direction_is_not_an_infinite_collision_plane():
    poses = translate([[0, 0, -.2]])
    moved, lift, valid = adjust(poses, [[0, 0, 0, .01]], [[1, 1, 0]])
    np.testing.assert_array_equal(moved, poses)
    assert valid.all() and not lift.any()
    poses = translate([[.008, 0, 0]])
    moved, lift, valid = adjust(poses, [[0, 0, 0, .01]], [[0, 0, 0]], up=(1, 0, 0))
    np.testing.assert_allclose(moved[0, :3, 3], [.01231, 0, 0], atol=2e-7)
    assert valid.all()


@pytest.mark.parametrize('empty_poses', [False, True])
def test_empty_points_or_poses_preserve_shapes(empty_poses):
    poses = translate([]) if empty_poses else translate([[0, 0, 0]])
    moved, lift, valid = adjust(poses, [[0, 0, 0, .01]], [])
    assert moved.shape == poses.shape and lift.shape == valid.shape == (len(poses),)
    np.testing.assert_array_equal(moved, poses)
