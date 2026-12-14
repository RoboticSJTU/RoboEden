"""Voxel-derived CAPT geometry, GPU ID mapping and stable context ownership."""
from pathlib import Path
import numpy as np
import pytest
import torch
from roboeden_robot import RobotRegistry
from roboeden_pointcloud import RGBDImage, VoxelGrid, voxelize, to_pointcloud
from roboeden_robot.motion_planning import VoxelUpdateResult

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def mp():
    return RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real').motion_planning


def observed_grid(center):
    transform=np.eye(4);transform[:3,3]=np.asarray(center)-[0,0,1]
    return voxelize([RGBDImage(np.full((3,3,3),128,np.uint8),np.ones((3,3),np.float32),
        [[1000,0,1.5],[0,1000,1.5],[0,0,1]],transform)])


def test_voxel_updates_match_rebuild_and_preserve_gpu_ids(mp):
    q=mp.configuration(mp.limits.mean(axis=1));ball=mp.native.fk(q)[0]
    a,b=observed_grid([8,8,8]),observed_grid([ball.x,ball.y,ball.z])
    context=mp.prepare_voxel_context(a)
    native_id=id(context.environment)
    assert mp.validate(q,context=context)
    for new in (b,b.clone(),a,voxelize([]),b):
        old=context.voxel_grid.indices.clone()
        result=mp.update_voxel_context(context,new)
        assert isinstance(result,VoxelUpdateResult)
        assert result.total_nanoseconds>=result.point_update.total_nanoseconds
        assert result.difference_nanoseconds>0 and context._voxel_state.point_ids.is_cuda
        assert id(context.environment)==native_id
        expected=mp.validate(q,pointcloud=to_pointcloud(new))
        assert mp.validate(q,context=context)==expected
        assert result.point_update.active_points==len(new)
        if torch.equal(old,new.indices):assert result.point_update.affected_leaves==0
    assert not mp.validate(q,context=context)
    with pytest.raises(ValueError,match='update_voxel_context'):mp.update_pointcloud(context,remove_ids=[0])


def test_voxel_transform_snapshot_and_input_errors_are_transactional(mp):
    q=mp.configuration(mp.limits.mean(axis=1))
    a=observed_grid([8,8,8]);transform=np.eye(4);transform[0,3]=.3
    context=mp.prepare_voxel_context(a,T_root_world=transform)
    expected=to_pointcloud(a,T_target_world=transform)
    ids=context._voxel_state.point_ids.clone()
    transform[0,3]=99;a.indices[0,0]-=1
    np.testing.assert_array_equal(to_pointcloud(context.voxel_grid,T_target_world=context._voxel_state.transform),expected)
    original=context.voxel_grid
    bad=VoxelGrid(original.indices,original.colors,original.counts,original.origin+1,original.voxel_radius)
    with pytest.raises(ValueError):mp.update_voxel_context(context,bad)
    assert context.voxel_grid is original and torch.equal(context._voxel_state.point_ids,ids)
    with pytest.raises(ValueError):mp.update_voxel_context(mp.prepare_context(),original)
    other=RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real').motion_planning
    with pytest.raises(ValueError):other.update_voxel_context(context,original)
    assert mp.validate(q,context=context)==mp.validate(q,pointcloud=expected)
