import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
from scene_assets_mcp.contracts import RepairPlan
from scene_assets_mcp.mesh import apply_plan,inspect,load

def operation(kind='cut_elliptic_cylinder'):
    return dict(kind=kind,center=[0,0,0],axis=[0,1,0],radial_u=[1,0,0],radius_u=.012,radius_v=.018,axial_min=-.02,axial_max=.02,target_radius=.015,selection_radius=.1,feather=0,reason='Fixture opening')

def test_boolean_opening_is_real_and_source_unchanged(tmp_path):
    source=tmp_path/'source.glb';trimesh.creation.box([.1,.01,.1]).export(source);before=source.read_bytes()
    result=apply_plan(source,dict(action='repair',rationale='Open handle aperture',confidence=1,operations=[operation()]),tmp_path/'repair')
    m=load(result['candidate_mesh']);m.merge_vertices(merge_tex=True,merge_norm=True)
    assert source.read_bytes()==before
    assert m.is_watertight and m.euler_number==0
    assert result['candidate']['closed_surface_genus_sum']==1
    hits,_,_=m.ray.intersects_location([[0,-.1,0]],[[0,1,0]])
    assert not len(hits)
    hits,_,_=m.ray.intersects_location([[.04,-.1,0]],[[0,1,0]])
    assert len(hits)==2
    with pytest.raises(FileExistsError):apply_plan(source,dict(action='repair',rationale='repeat',confidence=1,operations=[operation()]),tmp_path/'repair')

def test_ellipse_can_be_corrected_without_changing_axis(tmp_path):
    mesh=trimesh.creation.cylinder(radius=.03,height=.08,sections=96);mesh.vertices[:,0]*=1.5
    source=tmp_path/'ellipse.glb';mesh.export(source)
    op=operation('elliptic_scale');op.update(axis=[0,0,1],radius_u=.045,radius_v=.03,target_radius=.035,axial_min=-.1,axial_max=.1)
    r=apply_plan(source,dict(action='repair',rationale='Known elliptical fixture',confidence=1,operations=[op]),tmp_path/'fixed')
    ext=load(r['candidate_mesh']).extents
    assert np.allclose(ext,[.07,.07,.08],atol=1e-6)


def test_plan_allows_abstention_but_not_contradiction():
    RepairPlan(action='needs_more_evidence',rationale='Only oblique image',confidence=.3,operations=[])
    with pytest.raises(ValueError):RepairPlan(action='keep',rationale='No edit',confidence=.8,operations=[operation()])
