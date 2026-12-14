"""Geometry and per-view equivalence tests for the private FR3 run."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import pytest
from scipy.spatial.transform import Rotation

from roboeden_grasping.api import GraspGenerator
from roboeden_grasping.generator import _proxy_surface, _surface, _ProjectedView, _contact_view
from roboeden_grasping.proposals import _host_metrics


def test_contact_mask_identity():
    mask = np.array([[True]])
    view = _ProjectedView(None,mask,np.ones((1,3)),np.eye(4))
    assert _contact_view(view,mask) is view
    with pytest.raises(ValueError, match="original mask"):
        _contact_view(view,~mask)


def test_known_normals():
    rng = np.random.default_rng(123)
    points = rng.random((500,3)).astype("f")
    normals = rng.choice([-1.,1.],(500,3)).astype("f")
    opt = SimpleNamespace(surface_spacing_m=.04,max_surface_points=80)
    old_rng, new_rng = (np.random.default_rng(1) for _ in range(2))
    reference = _surface(points,normals,None,None,opt,old_rng,torch)[:2]
    result = _proxy_surface(points,normals,opt,new_rng,torch)
    torch.testing.assert_close(result,reference,rtol=0,atol=0)
    assert old_rng.random() == new_rng.random()


def test_metric_dtypes_and_order():
    chunks = []
    for n in (96, 96, 11):
        t = torch.arange(n,device="cuda:0")
        chunks.append(dict(score=t.float(),ok=t>5,contact=t.double(),weight=t.float()+2))
    result = _host_metrics(chunks,torch)
    assert list(result) == list(chunks[0])
    for key, value in result.items():
        ref = torch.cat([c[key] for c in chunks]).cpu().numpy()
        np.testing.assert_array_equal(value,ref,strict=True)


def test_closure_sphere_order():
    model = GraspGenerator("fr3_real",robot_configs=Path("runtime/resources/robots").resolve())._geometry.geometry
    rng = np.random.default_rng(310)
    for n in (1, 7, 96, 213):
        poses = np.repeat(np.eye(4,dtype="f")[None], n, axis=0)
        poses[:, :3, :3] = Rotation.random(n, random_state=rng).as_matrix()
        poses[:, :3, 3] = rng.uniform(-2,2,(n,3))
        widths = np.linspace(0,model.open_gap+.01,n,dtype="f")
        expected = model.closing_sets(poses,widths)
        actual = model._closing_tensor(poses,widths).cpu().numpy()
        np.testing.assert_array_equal(actual,expected,strict=True)
