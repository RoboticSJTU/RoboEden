"""Semantic direction survives bounded placement; previews never imply acceptance."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

SCRIPTS = Path(__file__).resolve().parents[3] / 'functions/scripts'
sys.path.insert(0, str(SCRIPTS))
import fit_model as fitting
import replication_runtime as runtime


def config():
    return runtime.read_config(runtime.DEFAULT)['fitting']


def test_direction_mapping_and_rejection_of_mirrors():
    rotation = fitting.rotation_from_review(dict(directions=dict(
        model_up=[0, 1, 0], model_front=[0, 0, -1], world_up=[0, 0, 1], world_front=[1, 0, 0])))
    np.testing.assert_allclose(rotation @ [0, 1, 0], [0, 0, 1], atol=1e-8)
    np.testing.assert_allclose(rotation @ [0, 0, -1], [1, 0, 0], atol=1e-8)
    with pytest.raises(ValueError, match='proper rotation'):
        fitting.rotation_from_review({'R_world_model': np.diag([-1, 1, 1]).tolist()})
    with pytest.raises(ValueError, match='parallel'):
        fitting.direction_basis([0, 1, 0], [0, -1, 0])


def test_good_enough_skips_solver_and_keeps_rotation_and_scale():
    mesh = trimesh.creation.box(extents=[.2, .15, .1])
    rotation = Rotation.from_euler('xyz', [21, -80, 45], degrees=True).as_matrix()
    translation = np.array([.3, -.1, .8])
    points = mesh.vertices @ rotation.T + translation + .002
    scale, result, info = fitting.fit_fixed_orientation(mesh.vertices, mesh.vertices, points, rotation, 1., translation, config())
    assert info['nfev'] == info['residual_calls'] == 0
    assert np.all(scale == 1) and info['rotation_locked']
    np.testing.assert_array_equal(result, translation)
    fields = fitting.transform_fields(scale, rotation, result)
    np.testing.assert_array_equal(np.array(fields['T_world_model_rigid'])[:3, :3], rotation)


def test_bad_geometric_target_cannot_flip_direction_or_exceed_bounds():
    mesh = trimesh.creation.box(extents=[.12, .2, .08])
    vertices = np.vstack([mesh.vertices, [.1, .07, -.03]])
    rotation = Rotation.from_euler('y', 35, degrees=True).as_matrix()
    opposite = Rotation.from_euler('y', 180, degrees=True).as_matrix() @ rotation
    points = vertices @ opposite.T + [.06, 0, 0]
    scale, translation, info = fitting.fit_fixed_orientation(vertices, vertices, points, rotation, 1., np.zeros(3), config())
    assert np.all((scale >= .85 - 1e-8) & (scale <= 1.15 + 1e-8))
    assert info['center_translation_change_m'] <= info['translation_limit_m'] + 1e-8
    assert info['nfev'] <= config()['max_nfev']
    np.testing.assert_array_equal(np.array(fitting.transform_fields(scale, rotation, translation)['T_world_model_rigid'])[:3, :3], rotation)


def test_explicit_raised_support_and_no_default_table_snap():
    mesh = trimesh.creation.box(extents=[.1, .1, .1])
    translation = np.array([0., 0., .85])
    points = mesh.vertices + translation
    _, no_snap, _ = fitting.fit_fixed_orientation(mesh.vertices, mesh.vertices, points, np.eye(3), 1., translation, config())
    assert no_snap[2] == .85
    plane = dict(normal=[0, 0, 1], offset_m=.802, supporter='observed_support', source='observed depth')
    scale, snapped, _ = fitting.fit_fixed_orientation(mesh.vertices, mesh.vertices, points, np.eye(3), 1., translation, config(), plane)
    assert np.isclose((mesh.vertices * scale + snapped)[:, 2].min(), .802)
    with pytest.raises(ValueError, match='Support correction exceeds'):
        fitting.fit_fixed_orientation(mesh.vertices, mesh.vertices, points, np.eye(3), 1., translation, config(), {**plane, 'offset_m': 0})


def setup_inputs(tmp_path):
    mesh = tmp_path / 'mesh.glb'
    model = trimesh.creation.box(extents=[.12, .2, .08])
    model.export(mesh)
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'objects': [{'id': 'item'}]}))
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps(dict(main_reviewed=True, status='image_selected', inventory_path='inventory.json',
        inventory_sha256=runtime.sha(inventory), objects={'item': dict(image_selected=True, mesh_path='mesh.glb', mesh_sha256=runtime.sha(mesh))})))
    for split in ('train', 'validation'):
        np.savez(tmp_path / f'{split}.npz', points_world_m=model.vertices + [0, 0, 1])
    observations = tmp_path / 'observations.json'
    observations.write_text(json.dumps(dict(world_frame='recorded_first_camera', table_plane_world=dict(normal=[0, 0, 1], basis_u_world=[1, 0, 0], offset_m=0),
        objects={'item': dict(train=dict(points_path='train.npz', source_frames=[0, 1]), validation=dict(points_path='validation.npz', source_frames=[2]))})))
    review = dict(object_id='item', mesh_sha256=runtime.sha(mesh), observations_sha256=runtime.sha(observations), main_reviewed=True,
        orientation_status='confirmed', same_state_confirmed=True, reason='Synthetic fixture orientation', source_frames=[0],
        critical_features=[dict(name='visible structural direction', matched=True)], evidence=['mesh.glb'], R_world_model=np.eye(3).tolist(),
        xyz_scale=[1, 1, 1], translation_world=[0, 0, 1])
    path = tmp_path / 'review.json'
    path.write_text(json.dumps(review))
    return mesh, selection, observations, path, review


@pytest.mark.parametrize('mutation,match', [
    ({'mesh_sha256': 'old'}, 'stale'),
    ({'orientation_status': 'unresolved'}, 'Unresolved'),
    ({'same_state_confirmed': False}, 'unchanged'),
    ({'source_frames': [99]}, 'this recording'),
])
def test_review_rejects_stale_unresolved_or_leaked_evidence(tmp_path, mutation, match):
    mesh, _, observations, path, review = setup_inputs(tmp_path)
    path.write_text(json.dumps({**review, **mutation}))
    with pytest.raises(ValueError, match=match):
        fitting.read_review(path, 'item', mesh, observations, json.loads(observations.read_text()))


@pytest.mark.parametrize('scales', [[1, 1, 1], [1.3, .8, 1.1]])
def test_cli_preview_then_review_preserves_transform_contract(tmp_path, scales):
    mesh, selection, observations, review, decision = setup_inputs(tmp_path)
    decision['xyz_scale'] = scales
    review.write_text(json.dumps(decision))
    vertices = fitting.load_mesh(mesh).vertices
    for split in ('train', 'validation'):
        np.savez(tmp_path / f'{split}.npz', points_world_m=vertices * scales + [0, 0, 1])
    command = [sys.executable, str(SCRIPTS / 'fit_model.py'), '--mesh', str(mesh), '--object-id', 'item',
               '--observations', str(observations), '--acceptance-manifest', str(selection), '--config', str(runtime.DEFAULT)]
    preview = tmp_path / 'preview'
    subprocess.run(command + ['--output', str(preview)], check=True, capture_output=True, text=True)
    candidates = json.loads((preview / 'orientation_candidates.json').read_text())
    assert len(candidates['candidates']) == config()['yaw_candidates']
    assert all('cost' not in candidate and 'rank' not in candidate for candidate in candidates['candidates'])
    assert not (preview / 'fit.json').exists()
    assert not json.loads((preview / 'orientation_review.template.json').read_text())['main_reviewed']
    output = tmp_path / 'fit'
    subprocess.run(command + ['--orientation-review', str(review), '--output', str(output)], check=True, capture_output=True, text=True)
    result = json.loads((output / 'fit.json').read_text())
    assert result['orientation_status'] == 'confirmed'
    assert result['status'] == 'needs_preview_review'
    np.testing.assert_allclose(result['xyz_scale'], scales)
    rigid = np.asarray(result['T_world_model_rigid'])
    matrix = np.asarray(result['model_to_world'])
    np.testing.assert_array_equal(rigid[:3, :3], np.eye(3))
    original = fitting.load_mesh(mesh)
    placed = fitting.load_mesh(output / 'placed_model.glb')
    expected = np.asarray(original.vertices) @ matrix[:3, :3].T + matrix[:3, 3]
    np.testing.assert_allclose(placed.vertices, expected, atol=1e-6)
    second = subprocess.run(command + ['--output', str(output)], capture_output=True, text=True)
    assert second.returncode != 0 and 'empty output directory' in second.stderr


def test_concise_orientation_decision_needs_no_feature_checklist(tmp_path):
    mesh, _, observations, path, review = setup_inputs(tmp_path)
    for key in ('critical_features', 'source_frames', 'same_state_confirmed', 'evidence'):
        review.pop(key)
    path.write_text(json.dumps(review))
    _, rotation, _, _ = fitting.read_review(path, 'item', mesh, observations, json.loads(observations.read_text()))
    np.testing.assert_array_equal(rotation, np.eye(3))


def test_one_selected_object_can_register_before_others(tmp_path):
    mesh, selection, _, _, _ = setup_inputs(tmp_path)
    inventory=tmp_path/'inventory.json'
    inventory.write_text(json.dumps({'objects':[{'id':'item'},{'id':'pending'}]}))
    data=json.loads(selection.read_text());data['inventory_sha256']=runtime.sha(inventory)
    selection.write_text(json.dumps(data))
    assert fitting.accepted_models(selection,'item',mesh)


def test_anisotropic_optimizer_adjusts_axes_without_changing_direction():
    mesh = trimesh.creation.box(extents=[.4, .4, .4])
    rotation = Rotation.from_euler('xyz', [20, -30, 15], degrees=True).as_matrix()
    target = np.array([1.12, .88, 1.04])
    translation = np.array([.2, .1, .5])
    points = (mesh.vertices * target) @ rotation.T + translation
    cfg = {**config(), 'distance_tolerance_m': .001, 'relative_distance_tolerance': .001}
    scale, fitted_translation, info = fitting.fit_fixed_orientation(
        mesh.vertices, mesh.vertices, points, rotation, 1., translation, cfg)
    assert info['scale_mode'] == 'anisotropic' and info['nfev'] > 0
    assert scale[0] > 1.05 and scale[1] < .95
    assert info['final_distance_quantile_m'] < info['initial_distance_quantile_m'] * .2
    np.testing.assert_array_equal(np.array(fitting.transform_fields(scale, rotation, fitted_translation)['T_world_model_rigid'])[:3, :3], rotation)


def test_uniform_mode_remains_available_and_rejects_unequal_initial_factors():
    mesh = trimesh.creation.box()
    cfg = {**config(), 'scale_mode': 'uniform'}
    scale, _, info = fitting.fit_fixed_orientation(mesh.vertices, mesh.vertices, mesh.vertices * 1.1,
                                                   np.eye(3), 1., np.zeros(3), cfg)
    assert np.ptp(scale) == 0 and info['scale_mode'] == 'uniform'
    with pytest.raises(ValueError, match='equal initial'):
        fitting.fit_fixed_orientation(mesh.vertices, mesh.vertices, mesh.vertices,
                                      np.eye(3), [1, 2, 1], np.zeros(3), cfg)


@pytest.mark.parametrize('scale', [[1, 0, 1], [1, -1, 1], [1, float('nan'), 1], [1, 2]])
def test_nonpositive_or_invalid_axis_scales_are_rejected(scale):
    with pytest.raises(ValueError, match='positive finite'):
        fitting.transform_fields(scale, np.eye(3), np.zeros(3))


def test_anisotropic_scale_keeps_reviewed_support_contact():
    mesh = trimesh.creation.box(extents=[.2, .1, .3])
    scale = np.array([1.2, .8, 1.1])
    rotation = Rotation.from_euler('xyz', [20, 45, -10], degrees=True).as_matrix()
    normal = rotation[:, 1]
    translation = normal * (.7 + .1 * .8 / 2)
    points = (mesh.vertices * scale) @ rotation.T + translation
    plane = dict(normal=normal, offset_m=.7)
    fitted_scale, fitted_translation, _ = fitting.fit_fixed_orientation(
        mesh.vertices, mesh.vertices, points, rotation, scale, translation, config(), plane)
    world = (mesh.vertices * fitted_scale) @ rotation.T + fitted_translation
    assert np.isclose((world @ normal).min(), .7)


@pytest.mark.parametrize('spare,used,status', [(False,False,'not_available'),(True,False,'held_out_from_fit'),
                                              (True,True,'used_for_orientation')])
def test_inline_decision_one_view_without_support(tmp_path,monkeypatch,spare,used,status):
    mesh,selection,observations,_,review=setup_inputs(tmp_path)
    doc=json.loads(observations.read_text())
    doc['table_plane_world']=None
    doc['objects']['item']['train']['source_frames']=[0]
    if not spare:
        del doc['objects']['item']['validation']
    runtime.save(observations,doc)
    review.update(observations_sha256=runtime.sha(observations),source_frames=[2 if used else 0])
    chosen=json.loads(selection.read_text())
    del chosen['main_reviewed'],chosen['status']
    chosen['objects']['item']['orientation_review']=review
    runtime.save(selection,chosen)
    out=tmp_path/'fit'
    monkeypatch.setattr(sys,'argv',['fit','--mesh',str(mesh),'--object-id','item','--observations',str(observations),
        '--acceptance-manifest',str(selection),'--config',str(runtime.DEFAULT),'--output',str(out)])
    fitting.main()
    fitted=json.loads((out/'fit.json').read_text())
    assert fitted['support_plane_world'] is None and fitted['validation_status']==status
    assert ('validation' in fitted['metrics'])==spare
    assert fitted['render_validation']['heldout_frames']==([2] if spare and not used else [])
    assert (out/'placed_model.glb').is_file()
