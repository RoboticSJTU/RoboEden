"""Approximate placement and actual-render recognition/feature gate contracts."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'functions/scripts'))
import fit_model, usage_checks
import replication_runtime as runtime


def test_semantic_first_profile_preserves_features_over_geometric_precision():
    cfg=runtime.read_config(runtime.DEFAULT)
    assert cfg['fitting']['method']=='semantic_first'
    assert cfg['fitting']['scale_mode']=='anisotropic'
    assert cfg['quality']['geometry_metrics']=='diagnostic'


def test_render_sam3_receives_rgb_and_observed_prompt_not_generated_masks(tmp_path):
    rgb=np.zeros((12,12,3),np.uint8);seg=np.zeros((12,12),int);seg[1:10,2:11]=3
    calls=[]
    def call(method,*args,**kwargs):
        calls.append((method,args,kwargs))
        if method=='prepare_image':return 'prepared'
        if method=='segment_prepared':return SimpleNamespace(masks=np.array([seg==3]),scores=[.9])
        return True
    result=usage_checks.rendered_sam3(rgb,seg,{'item':[3]},{'item':'blue object'},SimpleNamespace(call=call),tmp_path,0)
    assert calls[1]==('segment_prepared',('prepared','blue object'),{'confidence_threshold':.2})
    assert calls[-1][0]=='release_image'
    obj=result['objects']['item'];assert obj['status']=='requires_agent_instance_review'
    assert obj['candidates'][0]['target_purity']==1.
    assert Path(obj['overlay']).is_file()


def evidence(tmp_path):
    image=tmp_path/'render.jpg';image.write_bytes(b'preview-fixture')
    validation=tmp_path/'validation.json'
    data=dict(status='completed_requires_main_visual_review',phase='final',review_mode='preview',
              tests=dict(load=dict(completed=True,rigids=['item'],articulations=[])))
    validation.write_text(json.dumps(data))
    review=dict(validation_sha256=hashlib.sha256(validation.read_bytes()).hexdigest(),objects={'item':dict(
        approved=True,reason='Useful features and approximate layout',evidence=[str(image)])})
    return validation,data,review


def test_preview_decision_needs_no_additional_checks(tmp_path):
    path,data,review=evidence(tmp_path)
    result=usage_checks.assess_usage(path,review)
    assert result['approved_for_delivery']
    assert set(result['objects']['item']['checks'])=={'preview_approved','review_evidence_present'}
    review['objects']['item']['approved']=False
    assert not usage_checks.assess_usage(path,review)['approved_for_delivery']


def test_review_remains_bound_to_exported_preview(tmp_path):
    path,data,review=evidence(tmp_path)
    review['validation_sha256']='stale'
    with pytest.raises(ValueError,match='bytes'):usage_checks.assess_usage(path,review)
    review['validation_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    review['objects']['item']['evidence']=['missing.png']
    assert not usage_checks.assess_usage(path,review)['approved_for_delivery']


def test_articulation_uses_the_same_preview_decision(tmp_path):
    path,data,review=evidence(tmp_path)
    data['tests']['load']=dict(completed=True,rigids=[],articulations=['item'],joint_names={'item':['left','right']})
    path.write_text(json.dumps(data));review['validation_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    assert usage_checks.assess_usage(path,review)['approved_for_delivery']


def test_defaults_only_request_preview_work():
    cfg=runtime.read_config(runtime.DEFAULT)
    assert cfg['quality']['require_rendered_sam3'] is False
    assert set(cfg['validation'])=={'physics_hz','preview_views'}


def test_shared_decision_covers_assembled_scene_but_does_not_hide_an_exception(tmp_path):
    path,data,review=evidence(tmp_path)
    data['tests']['load']['rigids'].append('second')
    path.write_text(json.dumps(data))
    decision=review.pop('objects')['item']
    review.update(validation_sha256=runtime.sha(path),scene_review={**decision,'evidence':['render.jpg']})
    assert usage_checks.assess_usage(path,review)['approved_for_delivery']
    review['objects']={'second':{**decision,'approved':False}}
    assert not usage_checks.assess_usage(path,review)['approved_for_delivery']
