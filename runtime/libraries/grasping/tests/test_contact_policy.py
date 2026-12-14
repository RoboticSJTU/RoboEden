"""Contact directions and seating are local to each pad, not world height."""
import numpy as np
import pytest
import torch

from roboeden_grasping.contact_policy import bilateral


def evaluate(left, right, *, depth=.008, right_depth=None, observed_right=True):
    spacing = .002
    half = np.array([.008, .008])
    yl = torch.tensor([-.004, -.001, .001, .004])
    yr = yl.clone()
    xs = torch.ones_like(yl)*.012
    xyz = torch.cat([torch.stack([-xs,yl,0*yl+.008-depth],1),
                     torch.stack([xs,yr,0*yr+.008-(depth if right_depth is None else right_depth)],1)])[None]
    signs = torch.arange(8)<4
    sides=[signs[None], ~signs[None]]
    normal=torch.tensor([left]*4+[right]*4,dtype=torch.float32)[None]
    grids=[]
    for mask in sides:
        ij=((xyz[0,mask[0],1:]+.008)/spacing).floor().long().clamp(0,7)
        grid=torch.zeros(1,64,dtype=torch.bool);grid[0,ij[:,0]*8+ij[:,1]]=True
        grids.append(grid)
    return bilateral(xyz,normal,sides,grids,signs if not observed_right else torch.ones(8,dtype=torch.bool),
                     half,spacing,.5,2.)


def test_known_incompatible_cones_not_masked_by_symmetry():
    c=np.cos(np.deg2rad(43.));s=np.sin(np.deg2rad(43.))
    wedge=evaluate([-c,0,s],[c,0,s])
    assert wedge['cone_conflict'] and wedge['left_cone_reserve']<0 and wedge['right_cone_reserve']<0
    unknown=evaluate([-c,0,s],[c,0,s],observed_right=False)
    assert not unknown['cone_conflict']
    good=evaluate([-1.,0,0],[1.,0,0])
    assert not good['cone_conflict'] and good['cone_fit']==pytest.approx(1.)


def test_one_bad_normal_reduces_fit_and_weaker_seat_controls():
    a=evaluate([-1.,0,0],[.8,.6,0])
    assert a['left_cone_reserve']>0 and a['right_cone_reserve']<0
    assert a['cone_fit']<.5
    tip=evaluate([-1.,0,0],[1.,0,0],right_depth=.0005)
    deep=evaluate([-1.,0,0],[1.,0,0])
    assert tip['tip_only'] and not deep['tip_only']
    assert tip['seating_m']<deep['seating_m']


def test_slip_penalty_is_not_a_global_depth_gate():
    from roboeden_grasping.contact_policy import ContactPolicy, shallow_slip_penalty
    p = {
        'left_cone_reserve': torch.tensor([-.8, -.8, -.8, .2]),
        'right_cone_reserve': torch.tensor([.1, .1, .1, .2]),
        'seating_m': torch.tensor([.002, .002, .012, .002]),
    }
    conf = torch.tensor([1., .5, 1., 1.])
    loss = shallow_slip_penalty(p, conf, .008, .5, ContactPolicy())
    assert 0 < loss[0] < .25
    assert loss[1:].tolist() == [0., 0., 0.]
    torch.testing.assert_close(shallow_slip_penalty(p, conf, .008, .5, ContactPolicy(weak_contact_penalty=0)),
                               torch.zeros_like(loss))


def test_backwards_compatible_ranking_configuration(tmp_path):
    from pathlib import Path
    from roboeden_grasping.generator import _configuration
    from roboeden_grasping.contact_policy import ContactPolicy
    original=(Path(__file__).resolve().parents[2]/'config.toml').read_text()
    config=tmp_path/'config.toml'
    config.write_text(original.replace('balance_weight = 0.5','balance_weight = 0'))
    a,_=_configuration(config)
    config.write_text(original.replace('balance_weight = 0.5',''))
    b,_=_configuration(config)
    assert a==b and b.contact_policy==ContactPolicy()
    config.write_text(original + '\n[grasping_contact]\nweak_contact_penalty = 10\n')
    with pytest.raises(ValueError,match='weak_contact_penalty'):
        _configuration(config)
