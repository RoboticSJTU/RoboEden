"""Budget, input binding and reviewed selection invariants without GPU inference."""
import json,uuid
from pathlib import Path
import numpy as np
import pytest
import trimesh
from PIL import Image
from scene_assets_mcp import sam3d,jobs

def test_generation_budget_counts_failure_and_requires_feedback(context):
    run,root,sid,*_=context
    def call(feedback=''):return sam3d.start_generation(run,'apple',sid,0,'new viewpoint',feedback,42,60)
    assert call()['attempt']==1
    with pytest.raises(ValueError,match='feedback'):call()
    assert call('show the opening')['attempt']==2
    assert call('handle was occluded')['attempt']==3
    assert call('retry after transient GPU pressure')['attempt']==4
    with pytest.raises(ValueError,match='budget exhausted'):call('fourth retry')
    assert len(sam3d.attempts(run,'apple')['generations'])==4

def test_mask_change_rejected_before_attempt(context):
    run,root,sid,image,mask=context
    Image.new('L',(32,32),0).save(mask)
    with pytest.raises(ValueError,match='files changed'):
        sam3d.start_generation(run,'apple',sid,0,'view','',42,60)
    assert not sam3d.attempts(run,'apple')['generations']

def test_backup_budget(context):
    run,root,sid,image,mask=context
    baseline=image.with_suffix('.glb');trimesh.creation.box().export(baseline)
    for count in (1,2,3):
        assert sam3d.reserve_backup_revision(run,'apple',str(baseline),'fix observed detail')['feedback_revision_count']==count
    with pytest.raises(ValueError,match='budget exhausted'):sam3d.reserve_backup_revision(run,'apple',str(baseline),'again')

def test_selection_requires_review_and_snapshots_do_not_overwrite(context,tmp_path):
    run,root,sid,image,mask=context
    mesh=tmp_path/'model.glb';trimesh.creation.icosphere(subdivisions=1).export(mesh)
    review=tmp_path/'review.json'
    data=dict(object_id='apple',mesh_sha256=sam3d.digest(mesh),reviewed=True,quality_accepted=False,
        reason='best usable candidate',reference_images=[str(image)],render_images=[str(image)])
    jobs.save(review,data)
    with pytest.raises(ValueError,match='selected_for_delivery'):sam3d.select_model(run,'apple',str(mesh),str(review))
    data['selected_for_delivery']=True;jobs.save(review,data)
    a=sam3d.select_model(run,'apple',str(mesh),str(review))
    assert sam3d.selected_models(root)['selection_id']==a['selection_id']
    data['quality_accepted']=True;jobs.save(review,data)
    b=sam3d.select_model(run,'apple',str(mesh),str(review))
    assert a['generated_directory']!=b['generated_directory']
    assert (Path(a['generated_directory'])/'apple/model.glb').exists()
    (Path(b['generated_directory'])/'apple/model.glb').write_bytes(b'changed')
    with pytest.raises(ValueError,match='bytes changed'):sam3d.selected_models(root)




def test_native_review_does_not_request_metric_repairs(tmp_path,monkeypatch):
    from scene_assets_mcp import operations,render,mesh as mesh_tools
    monkeypatch.setattr(mesh_tools,'inspect',lambda *a,**kw:pytest.fail('Preview must not run topology inspection'))
    from scene_assets_mcp.core import vlm
    mesh=tmp_path/'native.glb';trimesh.creation.box().export(mesh)
    image=tmp_path/'reference.png';Image.new('RGB',(32,32)).save(image)
    monkeypatch.setattr(render,'previews',lambda *a,**kw:dict(contact=str(image)))
    def decide(prompt,images,schema,output):
        assert 'NOT metres' in prompt
        assert 'accepted' in schema['properties'] and 'operations' not in schema['properties']
        return dict(accepted=True,issues=[],reason='fixture appearance',improvements=[])
    monkeypatch.setattr(vlm,'decide',decide)
    result=operations.vlm_review(str(mesh),[str(image)],tmp_path/'review','',mesh_units='native')
    assert result['accepted']
    with pytest.raises(ValueError,match='not registered'):
        operations.vlm_review(str(mesh),[str(image)],tmp_path/'bad','',observed='cloud.npz',mesh_units='native')


@pytest.mark.parametrize('change', ['reference', 'provenance'])
def test_selection_rejects_changed_visual_evidence_or_provenance(context,tmp_path,change):
    run,root,sid,image,mask=context
    mesh=tmp_path/'model.glb';trimesh.creation.box().export(mesh)
    review=tmp_path/'review.json'
    jobs.save(review,dict(object_id='apple',mesh_sha256=sam3d.digest(mesh),reviewed=True,quality_accepted=True,
        reason='fixture review',reference_images=[str(image)],render_images=[str(image)]))
    selected=sam3d.select_model(run,'apple',str(mesh),str(review))
    if change=='reference':
        Image.new('RGB',(32,32),'blue').save(image)
    else:
        path=Path(selected['generated_directory'])/'apple/asset.json'
        data=json.loads(path.read_text());data['source']='changed';jobs.save(path,data)
    with pytest.raises(ValueError,match='changed'):
        sam3d.selected_models(root)


def test_pending_object_does_not_block_reviewed_snapshot(context,tmp_path):
    run,root,_,image,_=context
    jobs.save(root/'objects/objects.json',{'objects':[{'id':'apple'},{'id':'pending'}]})
    mesh=tmp_path/'mesh.glb';trimesh.creation.box().export(mesh)
    review=tmp_path/'review.json'
    jobs.save(review,dict(object_id='apple',mesh_sha256=sam3d.digest(mesh),reviewed=True,quality_accepted=True,
                          reason='Ready object',reference_images=[str(image)],render_images=[str(image)]))
    sam3d.select_model(run,'apple',str(mesh),str(review))
    assert set(sam3d.selected_models(root)['objects'])=={'apple'}
