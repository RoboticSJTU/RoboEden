"""Public RGB-D/camera-frame contract against captured and analytic geometry."""
import os
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from roboeden_grasping import GraspGenerator
from roboeden_pointcloud import RGBDImage
from roboeden_robot import discover

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).parent/'fixtures'


def observation(name='flashlight_gso_seed0'):
    data = np.load(FIXTURES/(name+'.npz'))
    image = RGBDImage(data['rgb'], data['depth'], data['K'], data['T_world_camera'])
    kwargs = dict(camera_name='robot0_eye_in_hand', depth=data['depth'], T_world_camera=data['T_world_camera'], T_world_root=data['T_world_camera'] @ data['T_camera_gripper'],
                  joints=data['observed_joints'], seed=int(name[-1]))
    return data, image, kwargs


@pytest.fixture(scope='module')
def generator():
    return GraspGenerator('libero_panda', robot_configs=ROOT/'resources/robots')


def test_source_collision_vertices_are_independent_and_do_not_query_collisions(generator,monkeypatch):
    def unexpected(*args,**kwargs):
        pytest.fail('Reading cached source vertices must not run collision detection')
    monkeypatch.setattr(generator._geometry.geometry.planning,'validate',unexpected)
    vertices=generator.collision_vertices()
    assert vertices.dtype==np.float32 and vertices.ndim==3 and vertices.shape[0]==2
    assert vertices.shape[2]==3 and np.isfinite(vertices).all()
    assert np.any(vertices[0]!=vertices[1])
    original=vertices.copy();vertices[:]=999
    np.testing.assert_array_equal(generator.collision_vertices(),original)


@pytest.mark.parametrize('name', ['flashlight_gso_seed0', 'mustard_bottle_ycb_006_seed0', 'candy_box_gso_seed2'])
def test_estimated_support_camera_results_preserve_frame_and_scores(generator, name):
    data, image, kwargs = observation(name)
    depth = image.depth.copy()
    poses, scores = generator.generate(image.rgb, data['mask'], **kwargs)
    world = image.T_world_camera @ poses
    assert isinstance(poses, np.ndarray) and isinstance(scores, np.ndarray)
    assert poses.dtype == scores.dtype == np.float32
    assert len(poses) > 0
    assert np.isfinite(scores).all()
    assert np.all(np.diff(scores) <= 0)
    np.testing.assert_array_equal(image.depth, depth)
    diag = generator.diagnostics
    assert diag['backend'] in {'geometry', 'free_space_backup', 'graspgenx_ranked'}
    stage = diag['stages'][diag['backend']]
    indices = stage['output_indices']
    np.testing.assert_allclose(world, stage['screened_poses'][indices], atol=2e-6)
    np.testing.assert_array_equal(scores, stage['screened_scores'][indices])
    assert diag['support']['status'] == 'estimated'
    assert diag['support']['bottom_height_at_target_center_m'] == pytest.approx(.6, abs=1e-5)
    # Return all unique passing candidates; their count depends on depth policy.
    assert len(poses) == stage['returned']
    assert diag['scene_after'] < diag['scene_before']
    assert diag['target_after'] == diag['target_before']


def test_load_only_gripper_and_intrinsics_without_full_robot(tmp_path):
    source = ROOT/'resources/robots/libero_panda'
    destination = tmp_path/'resources/robots/libero_panda'
    destination.mkdir(parents=True)
    files = ['robot_config.json', 'cameras.json', 'gripper_vamp.json', 'gripper_vamp.hh', 'gripper_spheres.urdf',
             'gripper_spheres.json', 'gripper_source.urdf']
    for name in files:
        shutil.copyfile(source/name, destination/name)
    # Hard links keep the real native binary and mesh fixtures inexpensive.
    for name in ['assets', json.loads((source/'robot_config.json').read_text())['python_bindings']['directory'], 'grasping_native']:
        shutil.copytree(source/name, destination/name, copy_function=os.link)
    # Only the existing geometry JSON is needed, not GraspGenX code or weights.
    descriptor = json.loads((source/'robot_config.json').read_text())['graspgenx_config']
    (destination/descriptor).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source/descriptor, destination/descriptor)
    unrelated = destination.parent/'unrelated'
    unrelated.mkdir()
    (unrelated/'robot_config.json').write_text('invalid JSON')
    assert list(discover(destination.parent, robot_id='libero_panda', model_kind='gripper')) == ['libero_panda/gripper']
    loaded = GraspGenerator('libero_panda', robot_configs=destination.parent)
    assert loaded._geometry.geometry.open_gap == pytest.approx(.079)
    assert loaded._geometry.geometry.depth_segments.shape == (3, 2, 3)
    assert not (destination/'robot.urdf').exists()
    assert not loaded._network.initialized


@pytest.mark.parametrize('changes', [dict(seed=-1), dict(seed=True), dict(seed=2**32),
    dict(T_world_camera=np.zeros((4, 4))),
    dict(joints=[np.nan, -2]), dict(joints=[0.])])
def test_invalid_capture_input_is_an_error(generator, changes):
    data, image, kwargs = observation()
    kwargs.update(changes)
    with pytest.raises(ValueError):
        generator.generate(image.rgb, data['mask'], **kwargs)


def test_invalid_mask_and_empty_observation(generator, monkeypatch):
    data, image, kwargs = observation()
    with pytest.raises(ValueError, match='mask'):
        generator.generate(image.rgb, data['mask'].astype(np.uint8), **kwargs)
    def unexpected(*args, **kwargs):
        pytest.fail('Empty masks must not launch the network')
    monkeypatch.setattr(generator._network, 'generate', unexpected)
    poses, scores = generator.generate(image.rgb, np.zeros_like(data['mask']), **kwargs)
    assert poses.shape == (0, 4, 4) and scores.shape == (0,)
    figure = generator.visualize(poses, scores)
    assert figure.layout.meta['grasp_count'] == 0


def test_unknown_support_uses_observed_surface_and_allows_network(generator, monkeypatch):
    data, image, kwargs = observation()
    image = RGBDImage(image.rgb, np.where(data['mask'], image.depth, 0), image.K, image.T_world_camera)
    kwargs['depth'] = image.depth
    calls = []
    def network(*args):
        calls.append(args)
        return np.empty((0, 4, 4), np.float32), np.empty(0, np.float32)
    monkeypatch.setattr(generator._network, 'generate', network)
    poses, scores = generator.generate(image.rgb, data['mask'], **kwargs)
    diagnostic = generator.diagnostics
    assert poses.shape == (len(scores), 4, 4)
    assert diagnostic['support']['status'] == 'insufficient_support'
    assert diagnostic['support_mode'] == 'observed_surface'
    stage = diagnostic['stages']['geometry']
    assert not stage['support_available']
    assert stage['center_of_mass_source'] == 'visible_surface_centroid'
    assert bool(calls) == (not len(poses))


def test_free_space_backing_is_tried_before_network(generator, monkeypatch):
    with np.load(FIXTURES/'compact_handle_drawer_seed0.npz') as data:
        source = {name: data[name].copy() for name in data.files}

    def unexpected(*args, **kwargs):
        pytest.fail('Free-space-backed candidates must be tried before GraspGenX')

    initialized_before = generator._network.initialized
    monkeypatch.setattr(generator._network, 'generate', unexpected)
    poses, scores = generator.generate(
        source['rgb'], source['mask'], 'robot0_eye_in_hand',
        depth=source['depth'], T_world_camera=source['T_world_camera'],
        T_world_root=source['T_world_camera'] @ source['T_camera_gripper'],
        joints=source['observed_joints'], seed=0)

    diagnostic = generator.diagnostics
    assert diagnostic['backend'] == 'free_space_backup'
    assert diagnostic['stages']['geometry']['returned'] == 0
    backup = diagnostic['stages']['free_space_backup']
    assert backup['returned'] > 0
    assert backup['backing_hypothesis']['inlier_fraction'] >= .6
    assert backup['free_space_ray_evidence']['kept'] > 0
    assert poses.shape == (len(scores), 4, 4) and len(poses) > 0
    assert np.isfinite(poses).all() and np.isfinite(scores).all()
    assert diagnostic['network_initialized'] == initialized_before


def test_network_runs_only_after_geometry_and_free_space_backup_are_empty(generator, monkeypatch):
    with np.load(FIXTURES/'compact_handle_drawer_seed0.npz') as data:
        source = {name: data[name].copy() for name in data.files}
    engine = generator._geometry
    calls = []

    def empty_geometry(**kwargs):
        stage = 'free_space_backup' if kwargs.get('_free_space_backup') else 'geometry'
        calls.append(stage)
        engine.diagnostics = {'returned': 0, 'stage': stage}
        return (engine.torch.empty((0, 4, 4), device='cuda:0'),
                engine.torch.empty((0,), device='cuda:0'))

    def empty_network(target, seed, proposal_count, proposal_chunk):
        calls.append('graspgenx')
        assert len(target) >= 30
        assert proposal_count > 0 and proposal_chunk > 0
        return np.empty((0, 4, 4), np.float32), np.empty(0, np.float32)

    def empty_rank(proposals, **kwargs):
        calls.append('rank_graspgenx')
        engine.diagnostics = {'returned': 0, 'proposal_count': len(proposals)}
        return (engine.torch.empty((0, 4, 4), device='cuda:0'),
                engine.torch.empty((0,), device='cuda:0'))

    monkeypatch.setattr(engine, 'generate', empty_geometry)
    monkeypatch.setattr(engine, 'rank', empty_rank)
    monkeypatch.setattr(generator._network, 'generate', empty_network)
    poses, scores = generator.generate(
        source['rgb'], source['mask'], 'robot0_eye_in_hand',
        depth=source['depth'], T_world_camera=source['T_world_camera'],
        T_world_root=source['T_world_camera'] @ source['T_camera_gripper'],
        joints=source['observed_joints'], seed=0)

    assert calls == ['geometry', 'free_space_backup', 'graspgenx', 'rank_graspgenx']
    assert poses.shape == (0, 4, 4) and scores.shape == (0,)
    assert generator.diagnostics['backend'] == 'graspgenx_ranked'
    assert generator.diagnostics['stages']['geometry']['stage'] == 'geometry'
    assert generator.diagnostics['stages']['free_space_backup']['stage'] == 'free_space_backup'
    assert generator.diagnostics['stages']['graspgenx_ranked']['proposal_count'] == 0


@pytest.mark.parametrize('backing_normal', [(0., 0., 1.), (0., 0., -1.), (1., 1., 1.)])
def test_public_free_space_fallback_with_horizontal_and_tilted_backing(generator, monkeypatch, backing_normal):
    from scipy.spatial.transform import Rotation
    from roboeden_grasping.free_space_probe import backing_plane

    with np.load(FIXTURES/'compact_handle_drawer_seed0.npz') as data:
        source = {name: data[name].copy() for name in data.files}
    image = RGBDImage(source['rgb'], source['depth'], source['K'], source['T_world_camera'])
    plane, _ = backing_plane(image, source['mask'])
    assert plane is not None
    desired = np.asarray(backing_normal) / np.linalg.norm(backing_normal)
    rotation, _ = Rotation.align_vectors(desired[None], plane[None, :3])
    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()
    camera = transform @ source['T_world_camera']
    capture = camera @ source['T_camera_gripper']
    engine = generator._geometry
    real_generate = engine.generate

    def primary_miss(**kwargs):
        # Exercise the real fallback after a primary miss, independent of
        # whether rotating gravity makes the primary branch find a candidate.
        if kwargs.get('_free_space_backup'):
            return real_generate(**kwargs)
        engine.diagnostics = {'returned': 0, 'reason': 'primary_miss_for_fallback_coverage'}
        return engine.torch.empty((0, 4, 4), device='cuda:0'), engine.torch.empty(0, device='cuda:0')

    def unexpected_network(*args, **kwargs):
        pytest.fail('Observed backing fallback must produce candidates before the network')

    monkeypatch.setattr(engine, 'generate', primary_miss)
    monkeypatch.setattr(generator._network, 'generate', unexpected_network)
    poses, scores = generator.generate(source['rgb'], source['mask'], 'robot0_eye_in_hand',
        depth=source['depth'], T_world_camera=camera, T_world_root=capture,
        joints=source['observed_joints'], seed=0)
    assert generator.diagnostics['backend'] == 'free_space_backup'
    assert len(poses) == len(scores) > 0
    assert np.isfinite(poses).all() and np.isfinite(scores).all()
    stage = generator.diagnostics['stages']['free_space_backup']
    np.testing.assert_allclose(stage['backing_hypothesis']['plane_normal_world'], desired, atol=2e-5)
    assert stage['free_space_ray_evidence']['kept'] > 0


def test_network_is_reused_and_does_not_change_random_state(generator):
    import torch
    data, image, kwargs = observation('candy_box_gso_seed2')
    # The parameterized acceptance call already initialized this real backend.
    if not generator._network.initialized:
        generator.generate(image.rgb, data['mask'], **kwargs)
    sampler = generator._network.sampler
    before_np = np.random.get_state()
    before_torch = torch.random.get_rng_state().clone()
    before_cuda = torch.cuda.get_rng_state().clone()
    generator.generate(image.rgb, data['mask'], **kwargs)
    assert generator._network.sampler is sampler
    after_np = np.random.get_state()
    assert before_np[0] == after_np[0] and before_np[2:] == after_np[2:]
    np.testing.assert_array_equal(before_np[1], after_np[1])
    assert torch.equal(before_torch, torch.random.get_rng_state())
    assert torch.equal(before_cuda, torch.cuda.get_rng_state())


def test_visualization_keeps_every_pose_with_its_score(generator):
    data, image, _ = observation('mustard_bottle_ycb_006_seed0')
    poses = np.linalg.inv(image.T_world_camera) @ data['expected_poses']
    scores = data['expected_scores']
    figure = generator.visualize(poses, scores, depth=image.depth, camera_name='robot0_eye_in_hand', mask=data['mask'])
    assert figure.layout.meta['grasp_count'] == len(poses) > 200
    np.testing.assert_array_equal(figure.data[-1].marker.color, scores)
    np.testing.assert_array_equal(figure.data[-2].line.color, np.repeat(scores, 5))
    assert len(figure.data[-2].x) == len(poses)*5
    assert 'camera frame' in figure.layout.title.text
    assert 'Plotly.newPlot' in figure.to_html(include_plotlyjs=True)
    with pytest.raises(ValueError, match='rigid'):
        generator.visualize(np.zeros((1, 4, 4)), [1])
    with pytest.raises(ValueError, match='mask requires'):
        generator.visualize(poses, scores, mask=data['mask'])


# All three options use the same positive-integer validator. Cover its types
# once, plus routing for the other two options.
@pytest.mark.parametrize('parameter,value', [
    ('max_candidates', value) for value in [0, -1, True, 1.5, '32']
] + [('max_anchors', 0), ('roll_samples', 0)])
def test_invalid_candidate_budget(generator, value, parameter):
    data, image, kwargs = observation()
    with pytest.raises(ValueError, match=f'{parameter} must be a positive integer'):
        generator.generate(image.rgb, data['mask'], **{parameter: value}, **kwargs)


def test_candidate_budget_override_applies_to_sampling_and_resets(tmp_path, monkeypatch):
    config = tmp_path/'config.toml'
    original = (ROOT/'libraries/config.toml').read_text().replace('max_candidates = 3072', 'max_candidates = 16')
    config.write_text(original)
    generator = GraspGenerator('libero_panda', robot_configs=ROOT/'resources/robots', config_path=config)
    data, image, kwargs = observation()
    # Keep this sampling test independent of neural weights when a small pool is empty.
    monkeypatch.setattr(generator._network, 'generate', lambda *args:
        (np.empty((0, 4, 4), np.float32), np.empty(0, np.float32)))
    for override, expected in [({}, 16), ({'max_candidates': 64}, 64),
                               ({}, 16), ({'max_candidates': None}, 16)]:
        poses, scores = generator.generate(image.rgb, data['mask'], **kwargs, **override)
        stage = generator.diagnostics['stages']['geometry']
        assert stage['configuration']['grasping']['max_candidates'] == expected
        assert generator.diagnostics['sampling']['max_candidates'] == expected
        assert stage['constructed'] == expected
        assert len(poses) == len(scores) <= expected
    assert config.read_text() == original


def test_anchor_and_roll_overrides_reach_sampler_and_reset(tmp_path, monkeypatch):
    import roboeden_grasping.generator as geometry
    config = tmp_path/'config.toml'
    original = (ROOT/'libraries/config.toml').read_text().replace('max_anchors = 192', 'max_anchors = 4').replace('roll_samples = 8', 'roll_samples = 2')
    config.write_text(original)
    generator = GraspGenerator('libero_panda', robot_configs=ROOT/'resources/robots', config_path=config)
    data, image, kwargs = observation()
    monkeypatch.setattr(generator._network, 'generate', lambda *args:
        (np.empty((0, 4, 4), np.float32), np.empty(0, np.float32)))
    rotations = geometry._rotations
    sampled = []

    def record_rotations(axes, count, torch):
        sampled.append((len(axes), count))
        return rotations(axes, count, torch)

    monkeypatch.setattr(geometry, '_rotations', record_rotations)
    for override, anchors, rolls in [({}, 4, 2),
            ({'max_anchors': 8, 'roll_samples': 4}, 8, 4),
            ({'max_anchors': 8}, 8, 2), ({'roll_samples': 4}, 4, 4),
            ({'max_anchors': None, 'roll_samples': None}, 4, 2), ({}, 4, 2)]:
        sampled.clear()
        generator.generate(image.rgb, data['mask'], **kwargs, **override)
        stage = generator.diagnostics['stages']['geometry']
        options = stage['configuration']['grasping']
        assert options['max_anchors'] == anchors and options['roll_samples'] == rolls
        assert generator.diagnostics['sampling'] == {
            name: options[name] for name in ('max_candidates', 'max_anchors', 'roll_samples')}
        pairs, count = sampled[0]
        assert 0 < pairs <= anchors * 6 and count == rolls
        assert stage['constructed'] == pairs * rolls
    assert config.read_text() == original


def test_configuration_changes_are_read_before_each_call(tmp_path):
    config = tmp_path/'config.toml'
    text = (ROOT/'libraries/config.toml').read_text()
    config.write_text(text)
    generator = GraspGenerator('libero_panda', robot_configs=ROOT/'resources/robots', config_path=config)
    data, image, kwargs = observation()
    generator.generate(image.rgb, np.zeros_like(data['mask']), **kwargs)
    assert generator.diagnostics['point_radius_m'] == .002
    config.write_text(text.replace('point_radius_m = 0.002', 'point_radius_m = 0.003'))
    generator.generate(image.rgb, np.zeros_like(data['mask']), **kwargs)
    assert generator.diagnostics['point_radius_m'] == .003
    config.write_text(text.replace('proposal_count = 3072', 'proposal_count = 0'))
    with pytest.raises(ValueError, match='proposal_count|positive integer'):
        generator.generate(image.rgb, data['mask'], **kwargs)


def test_intrinsics_from_config_ignore_stored_truth_poses(tmp_path):
    from roboeden_grasping.calibration import calibrated_image
    source = ROOT/'resources/robots/libero_panda'
    for name in ('robot_config.json', 'cameras.json'):
        shutil.copyfile(source/name, tmp_path/name)
    content = json.loads((tmp_path/'cameras.json').read_text())
    content['initial_robot_base_pose_world'] = 'must not be used'
    content['urdf'] = 'missing.urdf'
    for camera in content['cameras']:
        camera['extrinsics'] = camera['reference_world_pose'] = 'must not be used'
        if camera['name'] == 'robot0_eye_in_hand':
            camera['intrinsics']['K'][0][0] = 123.
    (tmp_path/'cameras.json').write_text(json.dumps(content))
    depth = np.ones((480, 640), np.float32)
    pose = np.eye(4);pose[:3, 3] = [1., 2., 3.]
    image = calibrated_image(tmp_path, 'robot0_eye_in_hand', np.zeros((480, 640, 3), np.uint8), depth, pose)
    assert image.K[0, 0] == 123.*640/256
    np.testing.assert_array_equal(image.T_world_camera, pose)
    content['cameras'][1]['intrinsics']['K'][0][0] = 234.
    (tmp_path/'cameras.json').write_text(json.dumps(content))
    image = calibrated_image(tmp_path, 'robot0_eye_in_hand', image.rgb, depth, pose)
    assert image.K[0, 0] == 234.*640/256


def test_camera_variant_is_used_by_generator():
    profile = 'variants/reconstructed_scene_gemini335/cameras.json'
    generator = GraspGenerator('libero_panda', robot_configs=ROOT/'resources/robots', camera_config=profile)
    data, image, kwargs = observation()
    generator.generate(image.rgb, np.zeros_like(data['mask']), **kwargs)
    calibration = json.loads((ROOT/'resources/robots/libero_panda'/profile).read_text())
    intrinsic = next(c for c in calibration['cameras'] if c['name']==kwargs['camera_name'])['intrinsics']
    expected = np.array(intrinsic['K'], float)
    expected[0] *= image.depth.shape[1]/1920
    expected[1] *= image.depth.shape[0]/1080
    np.testing.assert_allclose(generator.diagnostics['camera_K'], expected)


def test_camera_variant_rejects_identity_and_external_paths(tmp_path):
    from roboeden_grasping.calibration import calibrated_image
    shutil.copyfile(ROOT/'resources/robots/libero_panda/robot_config.json', tmp_path/'robot_config.json')
    variant = tmp_path/'variant.json'
    variant.write_text(json.dumps({'schema_version': 2, 'robot': 'different_robot'}))
    args=(tmp_path,'robot0_eye_in_hand',np.zeros((2,2,3),np.uint8),np.ones((2,2),np.float32),np.eye(4))
    with pytest.raises(ValueError, match='identity mismatch'):
        calibrated_image(*args,camera_config='variant.json')
    with pytest.raises(ValueError, match='must be inside'):
        calibrated_image(*args,camera_config='../external.json')


def test_robot_fk_observation_outputs_feed_generation_directly(generator):
    from roboeden_robot import RobotRegistry
    robot = RobotRegistry(ROOT/'resources/robots').robot('libero_panda')
    q = robot.configuration(robot.limits.mean(axis=1))
    camera_name = 'robot0_eye_in_hand'
    image = SimpleNamespace(name=camera_name, rgb=np.zeros((24, 32, 3), np.uint8),
                            depth=np.ones((24, 32), np.float32), extras={})
    state = SimpleNamespace(joint_names=robot.joint_names[:7], joint_positions=q[:7],
                            gripper_joint_positions=q[7:])
    observation = SimpleNamespace(robot_state=state, images=[image],
        robot_base_link=robot.spec.root_link, robot_base_pose_world=robot.initial_base_pose)
    frame = robot.observation_to_rgbd(observation)[0]
    poses, scores = generator.generate(frame.rgb, np.zeros(frame.depth.shape, bool), camera_name,
        depth=frame.depth, T_world_camera=frame.T_world_camera,
        T_world_root=robot.gripper_root_poses()[0], joints=state.gripper_joint_positions)
    assert poses.shape == (0, 4, 4) and scores.shape == (0,)
    np.testing.assert_array_equal(generator.diagnostics['camera_K'], frame.K)


@pytest.mark.skipif(os.environ.get('ROBOEDEN_TEST_GRASPGENX') != '1',
                    reason='Set ROBOEDEN_TEST_GRASPGENX=1 for the real model integration test')
def test_all_proposals_reuse_branch_certificates(monkeypatch):
    generator = GraspGenerator('libero_panda', robot_configs=ROOT/'resources/robots',
        network_source=os.environ.get('ROBOEDEN_GRASPGENX_SOURCE'),
        network_checkpoints=os.environ.get('ROBOEDEN_GRASPGENX_CHECKPOINTS'))
    engine=generator._geometry;rank=engine.rank;calls=[]
    def counted(*args,**kwargs):
        calls.append(len(args[0]))
        return rank(*args,**kwargs)
    monkeypatch.setattr(engine,'rank',counted)
    data,image,kwargs=observation('flashlight_gso_seed0')
    poses,scores=generator.generate(image.rgb,data['mask'],proposal_strategy='all',**kwargs)
    diag=generator.diagnostics;stage=diag['stages']['combined_ranked']
    assert len(poses)==len(scores)==len(stage['output_sources'])>0
    assert {'geometry','free_space_backup','graspgenx'} <= set(stage['proposal_sources'])
    assert np.all(np.diff(scores)<=0)
    assert len(calls)==1  # Only raw network proposals need rank/depth/closure.
    assert stage['reused_branch_certificates']


def test_capture_finger_overshoot_is_preserved_for_self_filter(generator,monkeypatch):
    data, image, kwargs = observation()
    measured = np.asarray(kwargs['joints'],dtype=float).copy()
    measured[0] = generator._planning.limits[0,1] + 1e-5
    kwargs['joints'] = measured
    original = generator._planning.filter_self_from_pointcloud
    calls = []
    def filtered(cloud,joints,**options):
        calls.append(np.array(joints))
        return original(cloud,joints,**options)
    monkeypatch.setattr(generator._planning,'filter_self_from_pointcloud',filtered)
    poses,scores = generator.generate(image.rgb,data['mask'],**kwargs)
    assert len(poses) == len(scores) > 0
    assert calls
    for joints in calls:np.testing.assert_array_equal(joints,measured)
    with pytest.raises(ValueError,match='outside published limits'):
        generator._planning.configuration(measured)
