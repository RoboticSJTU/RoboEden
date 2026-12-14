"""Acceptance of actual geometry, CUDA construction and native SIMD gates."""
from pathlib import Path
import time

import numpy as np
import pytest

from roboeden_grasping.generator import GraspGenerator
from roboeden_grasping.collision import SphereEnvironment, approach_sets, check_approach
from roboeden_robot import RobotRegistry

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def gripper():
    return RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real', 'gripper')


@pytest.fixture(scope='module')
def generator(gripper):
    return GraspGenerator(gripper)


def box(spacing=.002, extents=(.045, .04, .07)):
    points, normals = [], []
    extents = np.array(extents)
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        a, b = [np.linspace(-extents[i]/2, extents[i]/2, int(extents[i]/spacing)+1) for i in other]
        aa, bb = np.meshgrid(a, b)
        for sign in [-1, 1]:
            p = np.zeros((aa.size, 3)); n = p.copy()
            p[:, axis] = sign*extents[axis]/2
            p[:, other[0]], p[:, other[1]] = aa.ravel(), bb.ravel()
            n[:, axis] = sign
            points.append(p); normals.append(n)
    return np.concatenate(points).astype(np.float32), np.concatenate(normals).astype(np.float32)


def test_true_pad_geometry_from_urdf(generator):
    model = generator.geometry
    assert model.open_gap == pytest.approx(.07996, abs=1e-7)
    np.testing.assert_allclose(model.pad_center, [0, 0, .10365], atol=1e-7)
    np.testing.assert_allclose(model.pad_half, [.00875, .00925], atol=1e-7)
    assert model.spheres.shape == (117, 4)


def test_box_output_contract_and_bilateral_support(generator):
    points, normals = box()
    poses, scores = generator.generate(points, normals=normals, num_grasps=80, seed=17)
    assert len(poses) >= 5
    assert poses.device.type == scores.device.type == 'cuda'
    assert poses.shape == (len(scores), 4, 4)
    rotations = poses[:, :3, :3].cpu().numpy()
    np.testing.assert_allclose(rotations.transpose(0, 2, 1) @ rotations,
        np.broadcast_to(np.eye(3), rotations.shape), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-5)
    assert np.isfinite(scores.cpu().numpy()).all()
    diag = generator.diagnostics
    bilateral = diag['evidence'] == 'two_sided'
    assert bilateral.any()
    assert (diag['left_area_m2'][bilateral] >= generator.options.min_contact_area_m2).all()
    assert (diag['right_area_m2'][bilateral] >= generator.options.min_contact_area_m2).all()
    assert (diag['overlap_area_m2'][bilateral] > 0).all()


def test_single_visible_face_requests_observation_without_guessing(generator):
    points, normals = box()
    selected = normals[:, 0] == 1
    poses, _ = generator.generate(points[selected], normals=normals[selected], num_grasps=20)
    assert len(poses) == 0
    assert generator.diagnostics['needs_more_views']
    assert generator.diagnostics['requires_bilateral_evidence']


def test_opposite_observations_supply_real_bilateral_support(generator):
    from roboeden_pointcloud import RGBDImage
    frames = []
    K = np.array([[400., 0, 32], [0, 400., 32], [0, 0, 1]])
    for side in [-1, 1]:
        T = np.eye(4)
        T[:3, 3] = [side*.3, 0, 0]
        T[:3, :3] = np.column_stack([[0, -side, 0], [0, 0, 1], [-side, 0, 0]])
        frames.append(RGBDImage(np.zeros((64, 64, 3), np.uint8), np.full((64, 64), .2775, np.float32), K, T))
    masks = [np.ones((64, 64), bool)]*2
    assert len(generator.generate(image=frames[0], mask=masks[0])[0]) == 0
    poses, _ = generator.generate(images=frames, masks=masks, num_grasps=20)
    assert len(poses) > 0
    assert (generator.diagnostics['evidence'] == 'two_sided').all()
    np.testing.assert_allclose(generator.diagnostics['predicted_width_m'], .045, atol=2e-4)
    with pytest.raises(ValueError):
        generator.generate(images=frames, masks=masks[:1])
    with pytest.raises(ValueError):
        generator.generate(np.ones((3, 3)), images=frames, masks=masks)


def test_shallow_or_tiny_contact_is_rejected(generator):
    p = np.array([[x, y, z] for x in [-.02, .02] for y in [0, .0001] for z in [0, .0001]], dtype=np.float32)
    n = np.tile([1., 0, 0], (len(p), 1)); n[p[:, 0] < 0, 0] = -1
    assert len(generator.generate(p, normals=n)[0]) == 0


def test_seed_reproducible_and_empty_contract(generator):
    points, normals = box()
    first = generator.generate(points, normals=normals, num_grasps=8, seed=99)
    second = generator.generate(points, normals=normals, num_grasps=8, seed=99)
    np.testing.assert_array_equal(first[0].cpu(), second[0].cpu())
    np.testing.assert_array_equal(first[1].cpu(), second[1].cpu())
    for p, count in [(np.empty((0, 3)), 20), (points, 0)]:
        poses, scores = generator.generate(p, num_grasps=count)
        assert poses.shape == (0, 4, 4) and scores.shape == (0,)


@pytest.mark.parametrize('kwargs', [dict(num_grasps=-1), dict(num_grasps=True), dict(seed=-2),
    dict(normals=[[0, 0, 0]]), dict(collision_pointcloud=[]), dict(support_plane=[0, 0, 2, 0]),
    dict(camera_pose=np.zeros((4, 4))), dict(image=object(), mask=[]), dict(scene_pointcloud=[[np.nan, 0, 0]])])
def test_invalid_inputs_rejected(generator, kwargs):
    with pytest.raises((ValueError, TypeError)):
        generator.generate(np.ones((10, 3)), **kwargs)


def test_simd_mixed_lanes_tail_and_scalar_reference(generator):
    rng = np.random.default_rng(33)
    points = rng.uniform(-.1, .1, (100, 3)).astype(np.float32)
    sets = np.concatenate([rng.uniform(-.12, .12, (19, 7, 3)), rng.uniform(.001, .015, (19, 7, 1))], axis=-1).astype(np.float32)
    radius = .002
    distances = np.linalg.norm(sets[:, :, None, :3]-points[None, None], axis=-1)
    expected = (distances > sets[:, :, None, 3]+radius).all(axis=(1, 2))
    with SphereEnvironment(generator.library, points, sets[..., 3], radius) as env:
        result = env.check(sets)
        individual = np.concatenate([env.check(s[None]) for s in sets])
    assert result.any() and (~result).any()
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(individual, expected)


def test_collision_query_rejects_overlapping_spheres(generator):
    spheres = generator.geometry.spheres
    pose = np.eye(4, dtype=np.float32)[None]
    placed = approach_sets(pose, spheres, 0., .005)[0, 0]
    with SphereEnvironment(generator.library, placed[:, :3], spheres[:, 3], .002) as env:
        assert not check_approach(env, pose, spheres, 0., .005).any()


def test_mask_depth_entry_and_plane_orientation(generator):
    from roboeden_pointcloud import RGBDImage
    depth = np.ones((64, 64), dtype=np.float32)*.3
    K = np.array([[300., 0, 32], [0, 300., 32], [0, 0, 1]])
    image = RGBDImage(np.zeros((64, 64, 3), np.uint8), depth, K, np.eye(4))
    poses, _ = generator.generate(image=image, mask=np.ones((64, 64), bool), num_grasps=10)
    # One visible plane: missing opposing support must never become an executable pose.
    assert not len(poses) and generator.diagnostics['needs_more_views']
    with pytest.raises(ValueError):
        generator.generate(image=image, mask=np.ones((4, 4), bool))


def test_source_mesh_halfspace_catches_gap_in_inner_spheres(generator):
    model=generator.geometry
    choices=[]
    for axis in range(3):
        for sign in [-1,1]:
            normal=np.eye(3)[axis]*sign
            mesh_min=(model.source_vertices[0]@normal).min()
            sphere_min=(model.spheres[:,:3]@normal-model.spheres[:,3]).min()
            choices.append((sphere_min-mesh_min,normal,mesh_min,sphere_min))
    gap,normal,mesh_min,sphere_min=max(choices,key=lambda row:row[0])
    assert gap>1e-4
    plane=np.r_[normal,-(mesh_min+sphere_min)/2]
    assert ((model.spheres[:,:3]@normal+plane[3]-model.spheres[:,3])>0).all()
    assert not model.plane_valid(np.eye(4,dtype=np.float32)[None],plane)[0]


def test_normal_fit_does_not_mix_intersecting_surfaces_from_different_views():
    import torch
    from dataclasses import replace
    from roboeden_grasping.generator import _surface, _configuration
    a,b=np.meshgrid(np.linspace(-.01,.01,41),np.linspace(-.01,.01,41))
    first=np.c_[np.zeros(a.size),a.ravel(),b.ravel()]
    second=np.c_[a.ravel(),b.ravel(),np.full(a.size,.001)]
    points=np.vstack([first,second]).astype(np.float32)
    origins=np.vstack([np.tile([-.2,0,0],(len(first),1)),np.tile([0,0,.2],(len(second),1))])
    p,n,_=_surface(points,None,None,origins,replace(_configuration(None)[0],surface_spacing_m=.0005),np.random.default_rng(3),torch)
    p,n=p.cpu().numpy(),n.cpu().numpy()
    near=(np.abs(p[:,0])<1e-7)&(np.abs(p[:,2]-.001)<.002)&(np.abs(p[:,2]-.001)>1e-5)
    assert near.sum()>20
    np.testing.assert_allclose(n[near,0],-1,atol=1e-4)
