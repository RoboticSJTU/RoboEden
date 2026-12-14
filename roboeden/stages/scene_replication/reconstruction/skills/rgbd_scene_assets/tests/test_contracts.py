"""Geometry/config and durable budget invariants for the RGB-D skill."""
import json, sys
from pathlib import Path
import numpy as np
import cv2, pytest, trimesh

SCRIPTS=Path(__file__).resolve().parents[3]/'functions/scripts'
sys.path.insert(0,str(SCRIPTS))
import replication_runtime as runtime, fuse_observations, fit_model, validate_scene


def test_collision_default_and_legacy_run_config(tmp_path):
    config=runtime.read_config(runtime.DEFAULT)
    assert config['collision']==dict(backend='cuacd',profile='default')
    file=tmp_path/'config.json'
    config['collision']['profile']='fine'
    file.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='CuACD default'):
        runtime.read_config(file)
    config.pop('collision')
    file.write_text(json.dumps(config))
    assert 'collision' not in runtime.read_config(file)


def test_optical_z_backprojection():
    depth=np.ones((3,3))*2;mask=np.zeros((3,3),bool);mask[1,2]=True
    K=np.array([[2.,0,1],[0,2,1],[0,0,1]]);T=np.eye(4);T[:3,3]=[1,2,3]
    points,uv=fuse_observations.backproject(depth,mask,np.linalg.inv(K),T)
    assert np.allclose(points,[[2,2,5]]) and uv.tolist()==[[2,1]]


def test_feedback_budget_survives_resume_and_rejects_tampering(tmp_path):
    from scene_assets_mcp import jobs
    from scene_assets_mcp.rgbd_runs import digest
    cfg=runtime.read_config(runtime.DEFAULT);cfg['retries']['registration_attempts']=1
    jobs.save(tmp_path/'runtime_config.json',cfg)
    jobs.save(tmp_path/'run.json',dict(mode='recorded_rgbd',runtime_config_sha256=digest(tmp_path/'runtime_config.json')))
    assert runtime.reserve(tmp_path,'registration_attempts','anything','')['attempt']==1
    with pytest.raises(ValueError,match='exhausted'):runtime.reserve(tmp_path,'registration_attempts','anything','retry')
    with pytest.raises(ValueError,match='MCP'):runtime.reserve(tmp_path,'sam3d_generation_attempts','anything','')


@pytest.mark.parametrize('stage', ['sam3d_local_revision_attempts', 'articulation_revision_attempts'])
def test_model_revision_default_allows_five_not_six(tmp_path,stage):
    from scene_assets_mcp import jobs
    from scene_assets_mcp.rgbd_runs import digest
    cfg=runtime.read_config(runtime.DEFAULT)
    assert cfg['retries'][stage]==5
    jobs.save(tmp_path/'runtime_config.json',cfg)
    jobs.save(tmp_path/'run.json',dict(mode='recorded_rgbd',runtime_config_sha256=digest(tmp_path/'runtime_config.json')))
    for count in range(1,6):
        assert runtime.reserve(tmp_path,stage,'object','observed defect')['attempt']==count
    with pytest.raises(ValueError,match='exhausted'):
        runtime.reserve(tmp_path,stage,'object','another revision')


def test_fitting_checks_arbitrary_id_and_selected_bytes(tmp_path):
    mesh=tmp_path/'mesh.glb';trimesh.creation.box().export(mesh)
    inventory=tmp_path/'inventory.json';inventory.write_text(json.dumps({'objects':[{'id':'some_teapot'}]}))
    p=tmp_path/'selection.json';p.write_text(json.dumps(dict(main_reviewed=True,status='image_selected',inventory_path=str(inventory),inventory_sha256=runtime.sha(inventory),objects={'some_teapot':dict(image_selected=True,mesh_path=str(mesh),mesh_sha256=runtime.sha(mesh))})))
    assert fit_model.accepted_models(p,'some_teapot',mesh)
    mesh.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):fit_model.accepted_models(p,'some_teapot',mesh)
