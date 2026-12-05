import json
import pytest
from robot_spheres_mcp.model import digest, save
from robot_spheres_mcp.self_filter import model_reserve, with_reserve


def audit(tmp_path, gaps):
    save(tmp_path/'spheres.json', [dict(link=n, spheres=[[0,0,0,.01]]) for n in ['outer','finger','palm']])
    (tmp_path/'quality.json').write_text(json.dumps(dict(summary=dict(inner_links=['finger','palm']),links=[
        dict(link='outer',max_exposed_gap_m=0),
        *[dict(link=name,max_exposed_gap_m=value) for name,value in gaps]])))
    return digest(tmp_path/'spheres.json')


def test_per_link_rounding_and_robot_wide_maximum(tmp_path):
    source=audit(tmp_path,[('finger',.0021),('palm',.0101),('finger',.0032)])
    result=model_reserve(tmp_path,source)
    assert result['link_extra_margin_m']=={'outer':0,'finger':.0035,'palm':.0105}
    profile=with_reserve({'models':{'robot':{},'gripper':{}}},'robot',result)
    second={**result,'extra_margin_m':.0125}
    profile=with_reserve(profile,'gripper',second)
    assert profile['pointcloud_self_filter']['global_extra_margin_m']==.0125
    profile=with_reserve(profile,'gripper',result)
    assert profile['pointcloud_self_filter']['global_extra_margin_m']==.0105


@pytest.mark.parametrize('gap',[.0151,-.001,float('nan'),float('inf')])
def test_bad_or_unbounded_gap_rejected(tmp_path,gap):
    source=audit(tmp_path,[('finger',gap),('palm',.001)])
    with pytest.raises(ValueError):model_reserve(tmp_path,source)


def test_missing_link_and_stale_spheres_rejected(tmp_path):
    source=audit(tmp_path,[('finger',.001)])
    with pytest.raises(ValueError,match='Missing inner-link'):model_reserve(tmp_path,source)
    with pytest.raises(ValueError,match='does not match'):model_reserve(tmp_path,'0'*64)
