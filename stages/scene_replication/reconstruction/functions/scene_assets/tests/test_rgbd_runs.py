"""RGB-D input binding and configured budgets; no GPU/model invocation."""
import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
from scene_assets_mcp import jobs, sam3d, rgbd_runs


def freeze(root, generations=1, revisions=0):
    jobs.save(root/'runtime_config.json', {'retries':{'sam3d_generation_attempts':generations,'backup_revision_attempts':revisions}})
    jobs.save(root/'run.json', {'mode':'board_rgbd','runtime_config_sha256':rgbd_runs.digest(root/'runtime_config.json')})


def test_default_budget_allows_three_retries_not_four(context):
    import tomllib
    config=tomllib.loads((Path(__file__).resolve().parents[3]/'config/reconstruction.toml').read_text())
    count=config['retries']['sam3d_generation_attempts']
    assert count==4
    run,root,sid,*_=context;freeze(root.parent,generations=count)
    for i in range(4):
        result=sam3d.start_generation(run,'apple',sid,0,'different usable view','specific feedback' if i else '',42,60)
        assert result['remaining_attempts']==3-i
    with pytest.raises(ValueError,match='budget exhausted'):
        sam3d.start_generation(run,'apple',sid,0,'view','feedback',42,60)


def test_zero_revisions_and_tampered_config_rejected(context,tmp_path):
    run,root,sid,*_=context;freeze(root.parent)
    mesh=tmp_path/'mesh.glb';trimesh.creation.box().export(mesh)
    with pytest.raises(ValueError,match='budget exhausted'):
        sam3d.reserve_backup_revision(run,'apple',str(mesh),'change')
    jobs.save(root.parent/'runtime_config.json',{'retries':{'sam3d_generation_attempts':99}})
    with pytest.raises(ValueError,match='configuration changed'):
        sam3d.start_generation(run,'apple',sid,0,'view','',42,60)


def test_backup_revision_default_allows_five_not_six(context,tmp_path):
    import tomllib
    config=tomllib.loads((Path(__file__).resolve().parents[3]/'config/reconstruction.toml').read_text())
    count=config['retries']['backup_revision_attempts']
    assert count==5
    run,root,*_=context;freeze(root.parent,revisions=count)
    mesh=tmp_path/'mesh.glb';trimesh.creation.box().export(mesh)
    for i in range(1,6):
        assert sam3d.reserve_backup_revision(run,'apple',str(mesh),'observed defect')['feedback_revision_count']==i
    with pytest.raises(ValueError,match='budget exhausted'):
        sam3d.reserve_backup_revision(run,'apple',str(mesh),'another revision')


def test_create_without_vggt_and_reject_rgb_depth_mismatch(tmp_path,monkeypatch):
    monkeypatch.setenv('SCENE_ASSETS_HOME',str(tmp_path/'home'))
    source=tmp_path/'input';source.mkdir();video=source/'scene_rgb.mp4';video.write_bytes(b'fixture video bytes')
    k=[[100,0,16],[0,100,16],[0,0,1]]
    jobs.save(source/'calibration.json',dict(width=32,height=32,K=k,pixel_center_offset=.5,distortion=[0]*5))
    np.savez(source/'depth.npz',depth=np.ones((32,32),np.float32))
    dm=dict(rgb_sha256=rgbd_runs.digest(video),fps=30,width=32,height=32,K=k,pixel_center_offset=.5,sensor=dict(units='metre',depth_quantity='optical-axis Z'),frames=[dict(frame_id=0,timestamp_s=0,depth_path='depth.npz')])
    jobs.save(source/'depth_manifest.json',dm)
    config=dict(inputs=dict(video='scene_rgb.mp4',calibration='calibration.json',depth_manifest='depth_manifest.json'),board=dict(dictionary='DICT_4X4_50',squares_x=7,squares_y=5,square_length_m=.02,marker_length_m=.014,margin_m=.01),retries=dict(sam3d_generation_attempts=2,backup_revision_attempts=1))
    jobs.save(tmp_path/'config.json',config);jobs.save(tmp_path/'inventory.json',dict(objects=[dict(id='unseen_object_name')]))
    result=rgbd_runs.create_run(str(source),str(tmp_path/'config.json'),str(tmp_path/'inventory.json'))
    assert rgbd_runs.limits(result['run_id'])['sam3d_generation_attempts']==2
    manifest=json.loads((Path(result['directory'])/'run.json').read_text())
    assert 'checkpoint' not in manifest and manifest['mode']=='board_rgbd'
    video.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum mismatch'):
        rgbd_runs.create_run(str(source),str(tmp_path/'config.json'),str(tmp_path/'inventory.json'))
