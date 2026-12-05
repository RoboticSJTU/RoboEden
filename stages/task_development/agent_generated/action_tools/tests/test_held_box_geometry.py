"""Current depth refines grasp memory; unavailable depth never erases it."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pytest
from unittest.mock import patch
from roboeden_action_tools.scene_memory import SceneMemory
from roboeden_action_tools.held_geometry import refine_payload, _retained_prior

@dataclass
class Snapshot:
    T_root_eef: np.ndarray
    T_world_root: np.ndarray
    images: dict


def payload():
    x,y,z = np.meshgrid(np.linspace(-.02,.02,5),np.linspace(-.02,.02,5),np.linspace(.025,.065,5))
    points = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
    return dict(object_points=points, support_points=np.vstack((points, [[.5,.5,.5]])),
                support_normal=np.array([0.,0.,1.]), evidence={'holding':'planned_grasp'},
                T_root_eef=np.eye(4), attachment={'spheres':np.array([[0,0,0,1.]]), 'T_eef_object':np.eye(4)},target_prompt='block')


def test_empty_observation_is_not_holding_confirmation():
    old=payload()
    result, record=refine_payload(None,Snapshot(np.eye(4),np.eye(4),{}),
                            SimpleNamespace(pointcloud=np.empty((0,3))),old,config_path=None)
    assert record['reason']=='ok'
    assert record['observation_reason']=='held_geometry_unavailable'
    assert record['geometry_source']=='propagated_grasp_memory'
    assert not record['holding_confirmation'] and not record['rebuilt']
    assert result['attachment'] is old['attachment']
    np.testing.assert_array_equal(result['object_points'],old['object_points'])
    np.testing.assert_array_equal(result['support_points'],old['support_points'])
    assert result['cluster_points'].shape == (0,3)


def test_current_cluster_rebuilds_attachment_and_drops_remote_prior():
    old=payload(); calls=[]
    def attachment(points,**kwargs):
        calls.append(points)
        return {'spheres':np.array([[0,0,.04,.04]]),'T_eef_object':np.eye(4)}
    robot=SimpleNamespace(points_to_attachment=attachment)
    result, record=refine_payload(robot,Snapshot(np.eye(4),np.eye(4),{}),
                                  SimpleNamespace(pointcloud=old['object_points']),old,config_path=None)
    assert record['reason']=='ok' and record['rebuilt']
    assert len(calls)==1
    assert result['support_points'].max() < .1
    assert result['attachment']['spheres'][0,3]==.04


def test_background_component_cut_by_search_boundary_is_not_payload():
    old=payload()
    line=np.column_stack((np.linspace(.04,.3,100),np.zeros(100),np.zeros(100)))
    _, record=refine_payload(None,Snapshot(np.eye(4),np.eye(4),{}),
                            SimpleNamespace(pointcloud=line),old,config_path=None)
    assert record['reason']=='ok'
    assert record['geometry_source']=='propagated_grasp_memory'


def test_prior_in_observed_free_space_is_removed_but_occluded_prior_survives():
    frame=SimpleNamespace(T_world_camera=np.eye(4),K=np.diag([10.,10.,1.]),
                          depth=np.ones((10,10)),pixel_center_offset=0.)
    snapshot=Snapshot(np.eye(4),np.eye(4),{'camera':frame})
    cluster=np.array([[0,0,.97],[.02,.02,1.03]])
    points=np.array([[.01,.01,.98],[.01,.01,1.02]])
    np.testing.assert_allclose(_retained_prior(points,cluster,snapshot),points[1:])



@pytest.mark.parametrize('angle', [0., .7, 1.57])
@pytest.mark.parametrize('scale', [.6, 1., 1.8])
def test_memory_fallback_tracks_pose_and_object_scale(tmp_path, angle, scale):
    memory = SceneMemory(tmp_path, scope='test')
    memory.synchronize('grasp:1', 10, np.eye(4))
    old = payload()
    points = old['object_points'] * scale
    grasp_pose = np.eye(4)
    grasp_pose[:3, 3] = [.3, -.2, .1]
    memory.bind_held('object', points, old['attachment'], grasp_pose,
                     extent_points=points, estimate='planned_grasp')
    pose = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    pose[:3, 3] = [-.1, .25, .4]
    # An observation change makes holding uncertain; it does not discard geometry.
    memory.synchronize('after_return:2', 20, np.eye(4))
    remembered = memory.payload(pose)
    expected = (points - grasp_pose[:3, 3]) @ pose[:3, :3].T + pose[:3, 3]
    for _ in range(2):
        result, record = refine_payload(None, Snapshot(pose, np.eye(4), {}),
            SimpleNamespace(pointcloud=np.empty((0, 3))), remembered,
            config_path=None, directory=tmp_path)
        assert record['reason'] == 'ok' and not record['holding_confirmation']
        np.testing.assert_allclose(result['object_points'], expected)
        np.testing.assert_allclose(result['support_points'], expected)
        np.testing.assert_array_equal(result['attachment']['spheres'], old['attachment']['spheres'])
        assert result['evidence']['holding'] == 'uncertain'
        assert result['evidence']['geometry'] == 'propagated_grasp_memory'
    assert (tmp_path/'payload_estimate.npz').is_file()


def test_ambiguous_clusters_keep_memory_without_claiming_observed_rows():
    old = payload()
    cloud = np.array([[x, y, z] for x in (-.04, .04)
                      for y in (-.01, .01) for z in (.02, .03, .04, .05)])
    with patch('roboeden_action_tools.held_geometry.filter_outliers',
               return_value=SimpleNamespace(labels=np.repeat([0, 1], 8))):
        result, record = refine_payload(None, Snapshot(np.eye(4), np.eye(4), {}),
            SimpleNamespace(pointcloud=cloud), old, config_path=None)
    assert record['reason'] == 'ok'
    assert record['observation_reason'] == 'held_geometry_ambiguous'
    assert result['attachment'] is old['attachment']
    assert len(result['cluster_points']) == 0
    np.testing.assert_array_equal(result['object_points'], old['object_points'])


@pytest.mark.parametrize('invalidate', ['release', 'reset', 'forget'])
def test_invalidated_memory_cannot_be_used_as_fallback(tmp_path, invalidate):
    memory = SceneMemory(tmp_path, scope='test')
    memory.synchronize('grasp:1', 10, np.eye(4))
    old = payload()
    memory.bind_held('object', old['object_points'], old['attachment'], np.eye(4))
    if invalidate == 'release':
        memory.release(observation_id='release:2', step_index=20, measured_opening=1.)
    elif invalidate == 'reset':
        memory.synchronize('reset:0', 0, np.eye(4))
    else:
        memory.forget_held()
    with pytest.raises(ValueError, match='No held-object estimate'):
        memory.payload(np.eye(4))
