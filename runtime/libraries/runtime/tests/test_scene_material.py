"""Reconstruction material schemas used by Stage 3 scene reconstruction."""

from types import SimpleNamespace
import sys

import pytest

from roboeden_runtime.hosting.scene import _apply_material


@pytest.mark.parametrize(("estimates", "expected"), [
    ({"friction_estimate": .7, "restitution_estimate": .02}, (.7, .7, .02)),
    ({"friction_estimate": .7, "dynamic_friction_estimate": .4}, (.7, .4, .1)),
    ({"static_friction_estimate": .9, "dynamic_friction_estimate": .6, "restitution_estimate": .3}, (.9, .6, .3)),
])
def test_apply_material_preserves_bundle_estimates(estimates, expected, monkeypatch):
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(physx=SimpleNamespace(PhysxMaterial=lambda *v: v)))
    applied = []
    shape = SimpleNamespace(get_physical_material=lambda: SimpleNamespace(static_friction=.5, dynamic_friction=.5,
                            restitution=.1), set_physical_material=applied.append)
    _apply_material([shape], estimates)
    assert applied == [expected]
