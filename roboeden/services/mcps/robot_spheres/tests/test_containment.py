import copy
import json
import pytest
from robot_spheres_mcp.model import Model
from robot_spheres_mcp.pipeline import certify, finish_bundle, refine
from robot_spheres_mcp.containment import validate_inner, require_accepted_bundle
from robot_spheres_mcp.server import Options


@pytest.fixture
def model(tmp_path):
    path = tmp_path/'source.urdf'
    path.write_text('<robot name="fixture"><link name="jaw"><collision><origin xyz="0.02 0 0" rpy="0.3 0.2 0.1"/><geometry><box size="0.02 0.01 0.04"/></geometry></collision></link></robot>')
    return Model(path)


def test_containment_checks_radius_not_just_center(model):
    records = [dict(link='jaw',spheres=[[.02,0,0,.00499]])]
    assert validate_inner(model,records,['jaw'],.00001)['certified']
    records[0]['spheres'][0][3] = .0051
    before = copy.deepcopy(records)
    result = certify(model,records,repair=True,inner_links=['jaw'])
    assert not result['policy_certified']
    assert records == before


def test_outside_center_rejected(model):
    records = [dict(link='jaw',spheres=[[.02,.01,0,.001]])]
    assert not validate_inner(model,records,['jaw'],.00001)['certified']


def test_mixed_certificate_does_not_claim_outer_coverage(model,tmp_path):
    records = [dict(link='jaw',spheres=[[.02,0,0,.00499]])]
    options = Options(inner_links=['jaw'],evaluation_samples=1000).model_dump()
    certificate = certify(model,records,inner_links=['jaw'])
    assert certificate['policy_certified'] and not certificate['certified']
    directory = tmp_path/'bundle'
    directory.mkdir()
    result = finish_bundle(model,records,directory,options,certificate)
    assert result['quality']['exposed_surface_misses'] > 0
    manifest = json.loads((directory/'manifest.json').read_text())
    require_accepted_bundle(model,records,manifest,directory)
    with pytest.raises(ValueError,match='preserve'):
        refine(dict(model_dir=str(directory),options=Options().model_dump()),tmp_path/'invalid')
    records[0]['spheres'][0][3] = .006
    with pytest.raises(ValueError,match='containment'):
        require_accepted_bundle(model,records,manifest,directory)


def test_unknown_inner_links_rejected(model):
    with pytest.raises(ValueError,match='unique original'):
        validate_inner(model,[dict(link='jaw',spheres=[[.02,0,0,.004]])],['missing'],.00001)
