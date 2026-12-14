"""Cross-segment SIMD agrees with independent VAMP path checks and snapshots."""
import os
from pathlib import Path

import numpy as np
import pytest

from roboeden_robot import RobotRegistry

ROOT=Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def model():
    return RobotRegistry(ROOT/'runtime/resources/robots',native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR')).robot('fr3_real').motion_planning


def reference(model, a, b, env):
    path=model.native.Path()
    path.append(a); path.append(b)
    return path.validate(env)


# Exercise lane boundaries once, then payload routing in scalar/full/tail batches.
@pytest.mark.parametrize('payload,count',
    [(False, count) for count in [0, 1, 7, 8, 9, 33]] +
    [(True, count) for count in [1, 8, 33]])
def test_simd_segments_match_native_sampling_and_attachment(model,payload,count):
    q=model.configuration(model.limits.mean(axis=1))
    rng=np.random.default_rng(320+count)
    starts=np.repeat(q[None],count,axis=0)
    goals=starts.copy()
    starts[:,:7]+=rng.uniform(-.7,.7,(count,7))
    goals[:,:7]+=rng.uniform(-.7,.7,(count,7))
    if count:goals[0]=starts[0]  # Exact zero-length motion still checks its state.
    transform=np.eye(4);transform[2,3]=.4
    center=(np.asarray(model.native.eefk(q))@transform)[:3,3]
    attachment=dict(spheres=[[0,0,0,.02]],T_eef_object=transform) if payload else None
    env=model._make_environment(pointcloud=[center],point_radius=.002,
                               attachment=attachment,query_radius_range=(.001,.3))
    context=model.native.CollisionContext(env)
    np.testing.assert_array_equal(context.validate(starts),model.native.validate(starts,env,False))
    actual=context.validate_motions(starts,goals)
    expected=[reference(model,a,b,env) for a,b in zip(starts,goals)]
    np.testing.assert_array_equal(actual.valid,expected)
    assert actual.max_active_segments==min(count,8)
    if count:assert actual.simd_lane_checks>=count and actual.simd_batches>0


def test_between_endpoint_collision_and_independent_lanes(model):
    q=model.configuration(model.limits.mean(axis=1))
    a,b=q.copy(),q.copy();a[0],b[0]=-.65,.65
    transform=np.eye(4);transform[2,3]=.4
    center=(np.asarray(model.native.eefk(q))@transform)[:3,3]
    env=model._make_environment(pointcloud=[center],attachment=dict(spheres=[[0,0,0,.015]],T_eef_object=transform),
                               query_radius_range=(.001,.3))
    context=model.native.CollisionContext(env)
    assert all(context.validate(np.stack([a,b])))
    starts=np.stack([a]*17);goals=np.stack([a,b]*8+[a])
    result=context.validate_motions(starts,goals)
    np.testing.assert_array_equal(result.valid,[True,False]*8+[True])
    assert result.max_active_segments==8


def test_snapshot_is_owned_and_point_radius_boundary_matches(model):
    q=model.configuration(model.limits.mean(axis=1))
    env=model._make_environment()
    context=model.native.CollisionContext(env)
    sphere=model.native.fk(q)[0]
    env.add_sphere(model.backend.Sphere([sphere.x,sphere.y,sphere.z],.1))
    assert context.validate(q[None])==[True]
    assert model.native.CollisionContext(env).validate(q[None])==[False]
    # Test tangency and adjacent representable distances at the configured radius.
    for delta in [-2e-6,0,2e-6]:
        point=[sphere.x+sphere.r+.002+delta,sphere.y,sphere.z]
        boundary=model._make_environment(pointcloud=[point],point_radius=.002)
        ctx=model.native.CollisionContext(boundary)
        assert ctx.validate_motions(q[None],q[None]).valid==[reference(model,q,q,boundary)]


def test_bad_batches_and_empty_trajectory(model):
    context=model.native.CollisionContext(model._make_environment())
    q=model.configuration(model.limits.mean(axis=1))
    for a,b in [(np.zeros((1,8),'f4'),q[None]),(q[None],np.repeat(q[None],2,axis=0)),
                (np.full((1,9),np.nan,'f4'),q[None])]:
        with pytest.raises((ValueError,TypeError)):context.validate_motions(a,b)
    with pytest.raises(ValueError,match='empty'):model._validate_trajectories([np.empty((0,9))],context)


def test_public_workflows_use_shared_cross_trajectory_batches(model,monkeypatch):
    q=model.configuration(model.limits.mean(axis=1))
    calls=[]
    native=model.native.CollisionContext.validate_motions
    def record(self,a,b):
        calls.append((id(self),len(a)))
        return native(self,a,b)
    def forbidden(*args):
        raise AssertionError('Public workflows must not validate segments one by one')
    monkeypatch.setattr(model.native.CollisionContext,'validate_motions',record)
    monkeypatch.setattr(model.native.Path,'validate',forbidden)
    goals=np.tile(q,(3,1));goals[:,0]+=[-.2,.1,.3]
    plan=model.plan_trajectory(q,goals,time_limit=1,filtered_pointcloud=np.empty((0,3)))
    assert plan.success.all() and len(calls)==1 and calls[0][1]>3
    calls.clear()
    targets=model.eefk(np.stack([q,goals[1]]))[None]
    track=model.ik_track(targets,q,retry_configs=np.tile(q[:7],(3,1)))
    assert track.valid.all() and len(calls)==2
    assert len({owner for owner,_ in calls})==1 and all(n==3 for _,n in calls)
