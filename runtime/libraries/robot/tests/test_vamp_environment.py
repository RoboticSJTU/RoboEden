"""Lazy Robot cache, voxel updates and attachment-derived context isolation."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from roboeden_robot import RobotRegistry, VampEnvironment

ROOT=Path(__file__).resolve().parents[4]


@pytest.fixture
def robot():
    return RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real')


def observation(robot, depth=1., shift=0.):
    q=robot.configuration(robot.limits.mean(axis=1))
    base=robot.initial_base_pose.copy();base[0,3]+=shift
    return SimpleNamespace(robot_state=SimpleNamespace(joint_names=robot.joint_names[:7],
        joint_positions=q[:7].copy(),gripper_joint_positions=q[7:].copy()),
        robot_base_link=robot.spec.root_link,robot_base_pose_world=base,
        images=[SimpleNamespace(name=name,rgb=np.full((12,16,3),128,np.uint8),
            depth=np.full((12,16),depth,np.float32),extras={}) for name in robot.cameras])


def payload_at_point(environment):
    center=environment.pointcloud[len(environment.pointcloud)//2]
    eef=environment.observation.T_root_eef
    relative=np.eye(4);relative[:3,3]=(center-eef[:3,3])@eef[:3,:3]
    return dict(spheres=np.array([[0,0,0,.02]],np.float32),T_eef_object=relative)


def compare_queries(robot, environment, attachment=None):
    mp=robot.motion_planning;q=environment.observation.configuration.configuration
    states=np.repeat(q[None],9,axis=0);states[:,0]+=np.linspace(-.03,.03,len(states))
    rebuilt=mp.prepare_context(pointcloud=environment.pointcloud,attachment=attachment,
        point_radius=environment.point_radius,query_radius_range=environment.query_radius_range)
    np.testing.assert_array_equal(mp.validate(states,context=environment.context),mp.validate(states,context=rebuilt))
    np.testing.assert_array_equal(mp.validate_motions(states,states[::-1],context=environment.context),
                                  mp.validate_motions(states,states[::-1],context=rebuilt))


def test_observation_is_lazy_and_same_capture_reuses_geometry(robot,monkeypatch):
    assert robot.current_vamp_environment is None
    first=robot.capture_context(observation(robot),observation_id='first')
    assert robot.current_vamp_environment is None
    base=robot.prepare_vamp_environment(context=first)
    assert isinstance(base,VampEnvironment) and base.body_only and base.metrics['operation']=='build'
    assert not base.pointcloud.flags.writeable and not base.raw_pointcloud.flags.writeable
    original=base.context
    monkeypatch.setattr(robot.motion_planning,'filter_self_from_pointcloud',
        lambda *a,**k:pytest.fail('same observation must not be filtered again'))
    assert robot.prepare_vamp_environment(context=replace(first,images=dict(first.images))) is base
    assert base.context is original and base.metrics['operation']=='reuse'
    assert base.metrics['stages_ns']=={}
    metrics=base.metrics;metrics['stages_ns']['poison']=9
    assert base.metrics['stages_ns']=={}


def test_new_capture_updates_only_on_demand_and_keeps_ids(robot):
    first=robot.capture_context(observation(robot),observation_id='first')
    base=robot.prepare_vamp_environment();old_context=base.context
    old_points=base.pointcloud.copy()
    old_keys=base.voxels.indices.cpu().numpy().copy()
    old_ids=base.context._voxel_state.point_ids.cpu().numpy().copy()
    second=robot.capture_context(observation(robot,depth=1.01),observation_id='second')
    assert robot.current_vamp_environment is base and base.observation is first
    np.testing.assert_array_equal(base.pointcloud,old_points)
    assert robot.prepare_vamp_environment() is base
    assert base.context is old_context and base.observation is second
    assert base.metrics['operation']=='update'
    assert base.metrics['removed_points'] and base.metrics['added_points']
    new_ids=dict(zip(map(tuple,base.voxels.indices.cpu().numpy()),base.context._voxel_state.point_ids.cpu().numpy()))
    for key,point_id in zip(map(tuple,old_keys),old_ids):
        if key in new_ids:assert new_ids[key]==point_id
    with pytest.raises(ValueError):robot.prepare_vamp_environment(context=first)
    compare_queries(robot,base)


@pytest.mark.parametrize('include_attachment',[False,True])
def test_payload_derivative_filters_voxel_rows_and_never_poison_base(robot,include_attachment):
    robot.capture_context(observation(robot),observation_id='first')
    base=robot.prepare_vamp_environment();attachment=payload_at_point(base)
    original_points=base.pointcloud.copy();original_keys=base.voxels.indices.clone()
    derived=base.derive(attachment,include_attachment=include_attachment)
    assert not derived.body_only and len(derived.pointcloud)<len(base.pointcloud)
    assert robot.current_vamp_environment is base and base.body_only
    np.testing.assert_array_equal(base.pointcloud,original_points)
    assert torch.equal(base.voxels.indices,original_keys)
    workspace=base.raw_pointcloud[np.linalg.norm(base.raw_pointcloud.astype(np.float64),axis=1)<=base.workspace_radius]
    expected=robot.motion_planning.filter_self_from_pointcloud(workspace,
        base.observation.joints,attachment=attachment,point_radius=base.point_radius)
    np.testing.assert_array_equal(derived.pointcloud,expected)
    compare_queries(robot,derived,attachment if include_attachment else None)
    independent=derived.pointcloud.copy();ids=derived.context._voxel_state.point_ids.clone()
    robot.capture_context(observation(robot,depth=1.02),observation_id='second')
    robot.prepare_vamp_environment()
    np.testing.assert_array_equal(derived.pointcloud,independent)
    assert torch.equal(derived.context._voxel_state.point_ids,ids)
    compare_queries(robot,derived,attachment if include_attachment else None)
    robot.clear_vamp_environment()
    assert robot.current_vamp_environment is None
    compare_queries(robot,derived,attachment if include_attachment else None)


def test_fork_rebinds_attachment_without_changing_source(robot):
    mp=robot.motion_planning
    robot.capture_context(observation(robot));base=robot.prepare_vamp_environment()
    attachment=payload_at_point(base);held=base.derive(attachment)
    cleared=mp.fork_context(held.context)
    q=base.observation.configuration.configuration
    assert cleared.environment is not held.context.environment
    mp.update_voxel_context(cleared,held.voxels.select([]))
    np.testing.assert_array_equal(mp.validate(q,context=cleared),mp.validate(q))
    assert len(held.context.voxel_grid)>0 and len(base.voxels)>len(held.voxels)
    with pytest.raises(ValueError):mp.fork_context(base.context,attachment=dict(spheres=[[0,0,0,1.]],T_eef_object=np.eye(4)))
    compare_queries(robot,base)


def test_geometry_parameter_and_root_changes_rebuild_explicitly(robot):
    robot.capture_context(observation(robot));base=robot.prepare_vamp_environment();original=base.context
    assert robot.prepare_vamp_environment(point_radius=.001) is base
    assert base.context is not original and base.metrics['operation']=='build'
    original=base.context
    robot.capture_context(observation(robot,shift=.1))
    robot.prepare_vamp_environment(point_radius=.001)
    assert base.context is not original and base.metrics['rebuild_reason']
    compare_queries(robot,base)


def test_failed_inputs_preserve_cache_and_selected_view_context_is_supported(robot,monkeypatch):
    with pytest.raises(RuntimeError):robot.prepare_vamp_environment()
    with pytest.raises(TypeError):robot.prepare_vamp_environment(context=object())
    snapshot=robot.capture_context(observation(robot));name=next(iter(snapshot.images))
    selected=replace(snapshot,images={name:snapshot.images[name]})
    base=robot.prepare_vamp_environment(context=selected);original=base.context
    with pytest.raises(ValueError):robot.prepare_vamp_environment(context=replace(snapshot,owner=object()))
    with pytest.raises(ValueError):robot.prepare_vamp_environment(query_radius_range=(.1,.2))
    with pytest.raises(TypeError):base.derive(payload_at_point(base),include_attachment=1)
    robot.capture_context(observation(robot,depth=1.01))
    monkeypatch.setattr(robot.motion_planning,'filter_self_from_pointcloud',lambda *a,**k:(_ for _ in ()).throw(ValueError('bad filter')))
    with pytest.raises(ValueError):robot.prepare_vamp_environment()
    assert robot.current_vamp_environment is base and base.context is original


def test_workspace_config_rebuilds_and_updates_in_robot_frame(robot,tmp_path):
    shared=ROOT/'runtime/libraries/config.toml'
    config=tmp_path/'config.toml'
    config.write_text(shared.read_text())
    robot.capture_context(observation(robot),observation_id='workspace-first')
    base=robot.prepare_vamp_environment(config_path=config)
    assert base.workspace_radius==1.5
    assert np.all(np.linalg.norm(base.pointcloud.astype(np.float64),axis=1)<=1.5)
    assert base.metrics['workspace_excluded_points']>0
    original=base.context
    config.write_text(shared.read_text().replace('workspace_radius_m = 1.5','workspace_radius_m = 0.75'))
    robot.prepare_vamp_environment(config_path=config)
    assert base.context is not original and base.metrics['operation']=='build'
    assert base.workspace_radius==.75
    assert np.all(np.linalg.norm(base.pointcloud.astype(np.float64),axis=1)<=.75)
    robot.capture_context(observation(robot,depth=1.01,shift=.4),observation_id='workspace-shift')
    robot.prepare_vamp_environment(config_path=config)
    assert np.all(np.linalg.norm(base.pointcloud.astype(np.float64),axis=1)<=.75)
    robot.capture_context(observation(robot,depth=1.02,shift=.4),observation_id='workspace-update')
    robot.prepare_vamp_environment(config_path=config)
    assert base.metrics['operation']=='update'
    assert np.all(np.linalg.norm(base.pointcloud.astype(np.float64),axis=1)<=.75)
    compare_queries(robot,base)


def test_workspace_spherical_inclusive_boundary_and_empty():
    from roboeden_robot.vamp_environment import _workspace_rows
    points=np.array([[1.5,0,0],[0,0,-1.5],[1.50001,0,0],[1.1,1.1,0],[0,0,0]])
    assert _workspace_rows(points,1.5).tolist()==[0,1,4]
    assert _workspace_rows(np.empty((0,3)),1.5).tolist()==[]


def test_workspace_config_validation(tmp_path):
    from roboeden_robot.motion_planning.config import get_workspace_radius
    config=tmp_path/'config.toml'
    assert get_workspace_radius()==1.5
    for value in ('0','-1','nan','inf','true','"1.5"'):
        config.write_text('schema_version=1\n[motion_planning]\nworkspace_radius_m='+value)
        with pytest.raises(ValueError):get_workspace_radius(config)
    config.write_text('schema_version=1\n[motion_planning]\n')
    with pytest.raises(ValueError,match='Missing'):get_workspace_radius(config)
