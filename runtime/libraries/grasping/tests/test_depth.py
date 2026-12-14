"""Independent dense geometry and native VAMP checks of first-entry depth."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboeden_grasping.collision import deepest_poses, segment_depths, bounded_depths, SphereEnvironment, approach_sets, load_library
from roboeden_grasping.depth_geometry import depth_segments
from roboeden_grasping.generator import _configuration
from .test_generator import ROOT, generator, gripper, box


def sweep_config(width=.10, depth=.04, tip=.08, xy=(0., 0.)):
    return dict(extents_open=[width, .02, depth],
                offset_open=[*xy, tip-depth/2], fingertip_depth=tip)


def test_configured_outline_caps_a_sphere_model_gap(generator, monkeypatch):
    # Deliberately sparse sphere cover misses a real outline bridge. Width and
    # depth come exclusively from this robot-independent config dictionary.
    config = sweep_config()
    segments = depth_segments(config)
    spheres = np.array([[0., 0., 0., .005]], np.float32)
    monkeypatch.setattr(generator.geometry, 'depth_segments', segments)
    monkeypatch.setattr(generator.geometry, 'depth_geometry_config', config)
    monkeypatch.setattr(generator.geometry, 'spheres', spheres)
    initial = np.eye(4, dtype=np.float32)[None]
    points = np.array([[0., 0., .1]], np.float32)
    moved, diagnostic = generator._depth_poses(initial, points, None)
    expected = .1-(.08-.04)-generator.point_radius-1e-5
    assert diagnostic['depth_shift_m'][0] == pytest.approx(expected, abs=2e-8)
    assert diagnostic['depth_geometry_limited'][0]
    sphere_only, _, _ = deepest_poses(generator.library, initial, spheres, points, generator.point_radius)
    assert sphere_only[0, 2, 3]-moved[0, 2, 3] > .03
    # Native VAMP accepts both sphere poses, so it cannot replace the U cap.
    with SphereEnvironment(generator.library, points, spheres[:, 3], generator.point_radius) as env:
        sets = approach_sets(np.concatenate((moved, sphere_only)), spheres, 0., .005)[:, 0]
        assert env.check(sets).all()
    # Changing only config depth moves the bridge and the geometric cap by 10 mm.
    monkeypatch.setattr(generator.geometry, 'depth_segments', depth_segments(sweep_config(depth=.03)))
    other, _ = generator._depth_poses(initial, points, None)
    assert moved[0, 2, 3]-other[0, 2, 3] == pytest.approx(.01, abs=2e-8)


def test_existing_width_field_changes_finger_depth_cap(generator):
    pose = np.eye(4, dtype=np.float32)[None]
    point = np.array([[.05, 0., .1]], np.float32)
    narrow = segment_depths(generator.library, pose, depth_segments(sweep_config(width=.10)), point, .002)
    wide = segment_depths(generator.library, pose, depth_segments(sweep_config(width=.12)), point, .002)
    # Narrow: finger tip reaches the point first. Wide: it passes between the
    # fingers, with the rear bridge as the first boundary, 40 mm deeper.
    assert wide[0]-narrow[0] == pytest.approx(.04, abs=2e-8)


@pytest.mark.parametrize('key,value', [('extents_open', [0., .02, .04]),
    ('extents_open', [.08, .02, -.01]), ('extents_open', [True, .02, .04]),
    ('offset_open', [0., np.nan, .06]), ('fingertip_depth', np.inf)])
def test_bad_robot_outline_config(key, value):
    with pytest.raises(ValueError):
        depth_segments(dict(sweep_config(), **{key: value}))


def test_missing_outline_config_never_infers_from_model():
    with pytest.raises(ValueError, match='sweep'):
        depth_segments(None)
    with pytest.raises(ValueError, match='sweep'):
        depth_segments(dict(extents_open=[.08, .02, .04]))
    with pytest.raises(ValueError, match='disagree'):
        depth_segments(dict(sweep_config(), fingertip_depth=.2))


def test_three_line_boundary_against_independent_segment_distance(generator):
    rng = np.random.default_rng(107)
    segments = depth_segments(sweep_config(width=.079, depth=.05, tip=.1, xy=(.003, -.006)))
    poses = np.tile(np.eye(4, dtype=np.float32), (41, 1, 1))
    poses[:, :3, :3] = Rotation.random(len(poses), random_state=rng).as_matrix()
    points = rng.uniform(-.12, .12, (3000, 3)).astype(np.float32)
    shift = segment_depths(generator.library, poses, segments, points, .002)
    fused, _ = bounded_depths(generator.library, poses, segments, generator.geometry.spheres, points, .002)
    np.testing.assert_allclose(fused, shift, atol=2e-8)
    assert np.isfinite(shift).sum() > 35
    def distance(pose):
        world = segments.astype(float) @ pose[:3, :3].astype(float).T+pose[:3, 3]
        a, vector = world[:, 0], world[:, 1]-world[:, 0]
        delta = points[None]-a[:, None]
        fraction = np.clip(np.einsum('sni,si->sn', delta, vector)/(vector**2).sum(1)[:, None], 0., 1.)
        return np.linalg.norm(delta-fraction[:, :, None]*vector[:, None], axis=2).min()
    for pose, limit in zip(poses, shift):
        if not np.isfinite(limit):
            continue
        clear = pose.copy(); clear[:3, 3] += limit*clear[:3, 2]
        deeper = clear.copy(); deeper[:3, 3] += 2e-5*deeper[:3, 2]
        assert distance(clear) > .002-1e-8
        assert distance(deeper) < .002+1e-8


@pytest.mark.parametrize('count', [0, 1, 7, 8, 9, 137])
def test_fused_geometry_and_posed_vamp_match_independent_paths(generator, count):
    rng = np.random.default_rng(210)
    poses = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    if count:
        poses[:, :3, :3] = Rotation.random(count, random_state=rng).as_matrix()
    points = rng.uniform(-.1, .1, (1200, 3)).astype(np.float32)
    model = generator.geometry
    outline, sphere = bounded_depths(generator.library, poses, model.depth_segments,
                                    model.spheres, points, generator.point_radius)
    np.testing.assert_allclose(outline, segment_depths(generator.library, poses, model.depth_segments,
        points, generator.point_radius), atol=2e-8)
    _, expected, finite = deepest_poses(generator.library, poses, model.spheres, points, generator.point_radius)
    np.testing.assert_allclose(sphere, np.where(finite, expected, np.inf), atol=2e-8)
    if count:
        # Mixed free/colliding poses, including partial SIMD lanes.
        poses[count//2:, 2, 3] = .4
    with SphereEnvironment(generator.library, points, model.spheres[:, 3], generator.point_radius) as env:
        expanded = approach_sets(poses, model.spheres, 0., .005)[:, 0]
        np.testing.assert_array_equal(env.check_poses(poses, model.spheres), env.check(expanded))


def test_depth_vamp_rejection_is_preserved(generator, monkeypatch):
    import roboeden_grasping.generator as core
    monkeypatch.setattr(generator, 'options', replace(generator.options, depth_relaxation_m=.02))
    queries = []

    class RejectingEnvironment(SphereEnvironment):
        def check_poses(self, poses, spheres):
            queries.append(len(poses))
            return np.zeros(len(poses), dtype=bool)

    monkeypatch.setattr(core, 'SphereEnvironment', RejectingEnvironment)
    points, _ = box()
    initial = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    initial[1, 0, 3] = .001
    moved, diagnostic = generator._depth_poses(initial, points, None)
    # No candidate may bypass a rejecting collision backend, regardless of
    # how many endpoint/lift/depth queries the current strategy needs.
    assert queries and len(moved) == 6
    assert not diagnostic['depth_passed'].any()


def test_random_depth_matches_dense_float64_and_native_batch(generator):
    rng = np.random.default_rng(98)
    poses = np.tile(np.eye(4,dtype=np.float32),(137,1,1))
    poses[:,:3,:3] = Rotation.random(len(poses),random_state=rng).as_matrix()
    poses[:,:3,3] = rng.uniform(-.03,.03,(len(poses),3))
    spheres = generator.geometry.spheres
    points = rng.uniform(-.08,.08,(1203,3)).astype(np.float32)
    moved, shifts, passed = deepest_poses(generator.library,poses,spheres,points,.002)
    assert passed.all()
    expected = []
    for T in poses:
        local = (points.astype(float)-T[:3,3])@T[:3,:3].astype(float)
        delta = local[None,:,:2]-spheres[:,None,:2]
        remaining = (spheres[:,None,3].astype(float)+.002)**2-(delta**2).sum(-1)
        entry = local[None,:,2]-spheres[:,None,2]-np.sqrt(np.maximum(remaining,0))
        expected.append(np.where(remaining>=0,entry,np.inf).min()-1e-5)
    np.testing.assert_allclose(shifts,expected,atol=2e-8)
    deeper = moved.copy();deeper[:,:3,3] += 3e-5*deeper[:,:3,2]
    with SphereEnvironment(generator.library,points,spheres[:,3],.002) as env:
        # Full approach, endpoint, and strictly deeper queries are batched.
        sets = approach_sets(moved,spheres,.08,.005)
        assert env.check(sets.reshape(-1,len(spheres),4)).all()
        assert not env.check(approach_sets(deeper,spheres,0,.005)[:,0]).any()
    np.testing.assert_array_equal(moved[:,:3,:3],poses[:,:3,:3])


def test_first_collision_not_a_deeper_disconnected_gap(generator):
    T=np.eye(4,dtype=np.float32)[None]
    spheres=np.array([[0,0,0,.01]],np.float32)
    points=np.array([[0,0,.02],[0,0,.08],[.5,0,-1]],np.float32)
    moved,shift,valid=deepest_poses(generator.library,T,spheres,points,.002)
    assert valid.all()
    np.testing.assert_allclose(shift,[.00799],atol=2e-8)
    # A clear initial endpoint beyond a wall must move BACK before first entry.
    T[:,2,3]=.05
    other,_,_=deepest_poses(generator.library,T,spheres,points,.002)
    np.testing.assert_allclose(other,moved,atol=2e-8)
    _,_,valid=deepest_poses(generator.library,T,spheres,points[2:],.002)
    assert not valid.any()  # No finite collision boundary, no fabricated depth.


def test_relaxation_endpoints_fixed_lateral_pose_and_budget(generator):
    points,_=box();T=np.tile(np.eye(4,dtype=np.float32),(31,1,1))
    original=generator.options
    try:
        generator.options=replace(original,depth_relaxation_m=.02,max_candidates=60)
        poses,d=generator._depth_poses(T,points,None,seed=72)
        assert len(poses)==60
        offsets=d['depth_relaxation_sample_m'].reshape(-1,3)
        np.testing.assert_array_equal(offsets[:,0],0)
        np.testing.assert_allclose(offsets[:,2],.02)
        assert ((offsets[:,1]>0)&(offsets[:,1]<.02)).all()
        np.testing.assert_allclose(poses[:, :3,3],d['depth_initial_poses'][:,:3,3]+d['depth_shift_m'][:,None]*poses[:,:3,2])
        np.testing.assert_array_equal(T,np.tile(np.eye(4,dtype=np.float32),(31,1,1)))
    finally:
        generator.options=original


@pytest.mark.parametrize('value',['-0.1','nan','inf','true'])
def test_bad_depth_relaxation(tmp_path,value):
    path=tmp_path/'config.toml'
    path.write_text((ROOT/'runtime/libraries/config.toml').read_text().replace('depth_relaxation_m = 0.0',f'depth_relaxation_m = {value}'))
    with pytest.raises(ValueError,match='nonnegative'):
        _configuration(path)


@pytest.mark.parametrize('budget',[1,2,3])
def test_relaxation_small_budgets(generator,budget):
    original=generator.options
    try:
        generator.options=replace(original,depth_relaxation_m=.02,max_candidates=budget)
        p,_=box()
        poses,d=generator._depth_poses(np.eye(4,dtype=np.float32)[None],p,None)
        assert len(poses)==budget
        assert d['depth_relaxation_sample_m'][0]==0
        if budget>1:assert d['depth_relaxation_sample_m'][-1]==np.float32(.02)
    finally:generator.options=original


def test_generated_relaxation_preserves_usable_bilateral_contacts(gripper,tmp_path):
    from roboeden_grasping.generator import GraspGenerator
    cfg=tmp_path/'config.toml'
    cfg.write_text((ROOT/'runtime/libraries/config.toml').read_text().replace('depth_relaxation_m = 0.0','depth_relaxation_m = 0.02'))
    g=GraspGenerator(gripper,config_path=cfg)
    p,n=box();poses,_=g.generate(p,normals=n,num_grasps=100,seed=37)
    output = poses.cpu().numpy()
    assert len(output) > 10
    # Relaxation starts at the branch's collision-cleared zero-offset pose,
    # not necessarily at the unpadded first sphere boundary. A finite local
    # lift can already include clearance before any sampled retreat occurs.
    diag = g.diagnostics
    zero = diag['depth_relaxation_sample_m'] == 0
    initial = diag['depth_initial_poses'][zero]
    anchors = initial.copy()
    outline = segment_depths(g.library, initial, g.geometry.depth_segments, p, g.point_radius)
    _, sphere, valid = deepest_poses(g.library, initial, g.geometry.spheres, p, g.point_radius)
    local = diag['finite_contact_preserved'][zero]
    valid = valid & diag['depth_passed'][zero]
    regular = valid & ~local
    anchors[regular, :3, 3] += np.minimum(outline, sphere)[regular, None] * initial[regular, :3, 2]
    anchors[local, 2, 3] += diag['finite_contact_local_lift_m'][zero][local]
    with SphereEnvironment(g.library, p, g.geometry.spheres[:, 3], g.point_radius) as env:
        assert env.check_poses(output, g.geometry.spheres).all()
        assert env.check_poses(anchors[valid], g.geometry.spheres).all()
    # Check full translations and unchanged rotations, not just axial distance.
    samples = diag['depth_relaxation_sample_m'].reshape(len(initial), -1)
    assert np.all((samples >= 0) & (samples <= .02))
    sampled = anchors[:, None, :3, 3] - samples[:, :, None] * anchors[:, None, :3, 2]
    observed = []
    for pose in output:
        same = valid & (np.abs(anchors[:, :3, :3] - pose[:3, :3]).max(axis=(1, 2)) < 3e-7)
        matches = np.abs(sampled[same] - pose[:3, 3]).max(axis=2) < 3e-7
        assert matches.any()
        observed.extend(samples[same][matches])
    assert np.any(np.asarray(observed) > .005) and 0 in observed
    assert (diag['overlap_area_m2'] > 0).all()
