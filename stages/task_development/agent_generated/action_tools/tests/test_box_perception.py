"""CPU regressions for mandatory-box geometry and observed support selection."""
from types import SimpleNamespace
import numpy as np
import pytest
from roboeden_action_tools.box_perception import acquire_target, box_points
from roboeden_action_tools.timing import Timings


def scene():
    # Top-down camera: world Z points up, optical Z points down.
    T = np.diag([1., -1., -1., 1.]); T[2, 3] = 1.
    depth = np.ones((100, 100))
    depth[40:60, 40:60] = .95
    K = np.array([[500., 0, 50], [0, 500., 50], [0, 0, 1.]])
    v, u = np.indices(depth.shape)
    points = np.stack(((u - 50) / 500 * depth, -(v - 50) / 500 * depth, 1-depth), axis=-1).reshape(-1, 3)
    frame = SimpleNamespace(depth=depth, rgb=np.zeros((100,100,3),np.uint8), K=K,
                            T_world_camera=T, pixel_center_offset=0.)
    snapshot = SimpleNamespace(images={'top':frame}, T_world_root=np.eye(4), joints=np.zeros(1))
    return snapshot, points


def acquire(snapshot, cloud, hints):
    return acquire_target(snapshot, 'object', lambda s: SimpleNamespace(pointcloud=cloud),
                          Timings(), hints=hints, target_radius_m=0)


def test_box_removes_support_preserves_environment_and_emits_geometry_mask():
    snapshot, cloud = scene(); before = cloud.copy()
    _, masks, points, environment, record = acquire(snapshot, cloud, {'top':(.35,.35,.65,.65)})
    assert len(points) == 400
    assert np.allclose(points[:, 2], .05)
    assert masks['top'].sum() == 400
    assert record['support_removed_points'] > 0
    np.testing.assert_array_equal(environment.pointcloud, before)
    assert record['method'] == 'box_depth_geometry'


def test_missing_empty_invalid_and_unknown_boxes_fail():
    snapshot, cloud = scene()
    for hints in ({}, {'missing':(0,0,1,1)}, {'top':(.8,.2,.3,.5)}):
        with pytest.raises(ValueError):
            acquire(snapshot, cloud, hints)


def test_destination_box_is_not_expanded_to_full_table():
    snapshot, cloud = scene()
    rows, _ = box_points(snapshot, cloud, {'top':(.05,.05,.3,.3)})
    assert len(rows) < len(cloud) / 10
    assert np.allclose(cloud[rows, 2], 0)


def test_no_depth_returns_empty_not_a_fabricated_target():
    snapshot, cloud = scene()
    snapshot.images['top'].depth[:] = 0
    assert not len(acquire(snapshot, cloud, {'top':(.35,.35,.65,.65)})[2])


def test_same_height_neighbor_outside_box_not_acquired():
    snapshot, cloud = scene()
    # An additional remote observed cluster must remain an obstacle only.
    distant = cloud[4040:4060] + [.5,0,0]
    cloud = np.vstack((cloud, distant))
    result = acquire(snapshot, cloud, {'top':(.35,.35,.65,.65)})
    assert len(result[2]) == 400
    assert len(result[3].pointcloud) == 10020


def test_two_competing_central_clusters_require_reboxing():
    snapshot, _ = scene()
    frame = snapshot.images['top']; frame.depth[:] = 1
    frame.depth[45:55,35:45] = .95
    frame.depth[45:55,55:65] = .95
    from roboeden_action_tools.perception import mask_world_points
    _, cloud = mask_world_points(frame, np.ones(frame.depth.shape, bool))
    with pytest.raises(ValueError, match='target_geometry_ambiguous'):
        acquire(snapshot, cloud, {'top':(.3,.3,.7,.7)})


def test_two_view_boxes_intersect_in_world_not_pixel_coordinates():
    snapshot, cloud = scene()
    frame = snapshot.images['top']
    other = SimpleNamespace(**vars(frame))
    other.depth = np.ones_like(frame.depth)
    # A second camera with identical geometry but a disjoint ROI must reject
    # association, never union two independently selected object regions.
    snapshot.images['other'] = other
    rows, _ = box_points(snapshot, cloud, {'top':(.35,.35,.65,.65),'other':(.05,.05,.2,.2)})
    assert len(rows)==0


def test_acquisition_preserves_source_depth_and_saves_selected_geometry(tmp_path):
    snapshot, cloud = scene()
    depth = snapshot.images['top'].depth.copy()
    original = cloud.copy()
    result = acquire_target(snapshot, 'object', lambda _: SimpleNamespace(pointcloud=cloud),
                            Timings(), hints={'top':(.35,.35,.65,.65)}, directory=tmp_path)
    np.testing.assert_array_equal(snapshot.images['top'].depth, depth)
    np.testing.assert_array_equal(cloud, original)
    assert result[1]['top'].sum() == len(result[2]) == 400
    with np.load(tmp_path/'perception.npz') as evidence:
        assert {'raw_target_points', 'added_target_points', 'removed_target_points'} <= set(evidence.files)
        np.testing.assert_array_equal(evidence['points'], result[2])


def test_excluded_camera_contributes_obstacles_but_not_target_depth():
    snapshot, cloud = scene()
    selected = snapshot.images['top']
    excluded = SimpleNamespace(**vars(selected))
    excluded.depth = selected.depth.copy()
    selected.depth[40:50,40:60] = 0
    snapshot.images['excluded'] = excluded
    result = acquire_target(snapshot, 'object', lambda _: SimpleNamespace(pointcloud=cloud),
                            Timings(), hints={'top':(.35,.35,.65,.65)}, camera_ids=['top'],
                            target_radius_m=.02, max_isolated_points=8)
    assert len(result[2]) == 200
    assert not result[1]['excluded'].any()
    assert len(result[3].pointcloud) == 10000


@pytest.mark.parametrize("offset", [0., .5, 1.])
def test_roi_culling_preserves_dense_frustum_boundaries(offset):
    from roboeden_action_tools.box_perception import box_masks
    from roboeden_action_tools.perception import mask_in_hint
    snap, _ = scene()
    frame = snap.images['top']
    frame.pixel_center_offset = offset
    frame.depth[17, 10] = np.nan
    cam = SimpleNamespace(**vars(frame))
    cam.T_world_camera = frame.T_world_camera.copy()
    cam.T_world_camera[0, 3] += .015
    snap.images['other'] = cam
    hints = {'other': (.005, .010, .8, .72), 'top': (.015, .10, .51, .42)}
    actual = box_masks(snap, hints)
    for name, frame in snap.images.items():
        expected = np.ones(frame.depth.shape, bool)
        for source, box in hints.items():
            expected = mask_in_hint(frame, expected, snap.images[source], box)
        np.testing.assert_array_equal(actual[name], expected)
