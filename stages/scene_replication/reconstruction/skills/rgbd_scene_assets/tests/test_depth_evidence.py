"""Depth persistence must expose real finite overlap without changing metrics."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'functions/scripts'))
from render_checks import write_depth_evidence, object_metrics


def test_signed_depth_and_invalid_pixels_are_saved(tmp_path):
    observed=np.array([[1.,0.,np.nan],[1.,1.,1.]],np.float32)
    rendered=np.array([[.99,1.,1.],[1.02,np.inf,1.]],np.float32)
    render=SimpleNamespace(depth=rendered,segmentation=np.ones((2,3),np.uint32))
    masks={'item':np.ones((2,3),bool)}
    before_observed=observed.copy();before_rendered=rendered.copy()
    rows=write_depth_evidence(tmp_path,4,render,observed,masks,{'item':[1]})
    data=np.load(tmp_path/rows[0]['arrays'])
    assert data['valid_overlap'].sum()==3
    assert np.isclose(data['residual_m'][0,0],-.01)
    assert np.isclose(data['residual_m'][1,0],.02)
    assert np.isnan(data['residual_m'][0,1])
    assert (tmp_path/rows[0]['image']).is_file()
    np.testing.assert_equal(observed,before_observed)
    np.testing.assert_equal(rendered,before_rendered)


def test_foreground_exclusion_matches_scalar_metrics(tmp_path):
    observed=np.ones((10,10),np.float32);rendered=np.ones_like(observed)*1.01
    render=SimpleNamespace(depth=rendered,segmentation=np.ones_like(observed,np.uint32))
    target=np.ones_like(observed,bool);other=np.zeros_like(target);other[:2]=True
    masks={'item':target,'foreground':other};ids={'item':[1]}
    metrics=object_metrics(0,'train',render,observed,masks,ids,tmp_path,{})
    rows=write_depth_evidence(tmp_path,0,render,observed,masks,ids)
    assert rows[0]['valid_overlap_pixels']==metrics[0]['depth_overlap_pixels']==80
    data=np.load(tmp_path/rows[0]['arrays'])
    assert not data['valid_overlap'][:2].any()


def test_missing_observed_mask_has_no_fabricated_evidence(tmp_path):
    render=SimpleNamespace(depth=np.ones((3,3)),segmentation=np.ones((3,3),np.uint32))
    assert write_depth_evidence(tmp_path,0,render,np.ones((3,3)),{}, {'item':[1]})==[]
    assert not list(tmp_path.iterdir())
