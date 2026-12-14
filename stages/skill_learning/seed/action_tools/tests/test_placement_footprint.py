"""A destination center inside a convex hull is insufficient footprint support."""
import numpy as np
import pytest
from roboeden_action_tools.placement import placement_candidates


def table(radius=.10):
    x,y = np.meshgrid(np.arange(-radius,radius+.001,.005),np.arange(-radius,radius+.001,.005))
    return np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))


def candidates(surface, **options):
    object_points=np.array([[x,y,z] for x in (-.0225,.0225) for y in (-.0225,.0225) for z in (.3,.345)])
    pose=np.eye(4);pose[2,3]=.32
    attachment={'spheres':np.array([[0,0,0,.04]]),'T_eef_object':np.eye(4)}
    return placement_candidates(surface,object_points,pose,attachment,np.array([0.,0.,1.]),.005,
                                support_normal=np.array([0.,0.,1.]),target_points=surface, **options)


def test_full_observed_support_accepts_footprint():
    poses,_,_=candidates(table())
    assert len(poses)>0


def test_tabletop_sampling_and_actual_object_bottom():
    poses, _, info = candidates(table(.25))
    samples = info["samples"]
    assert len(info["sites"]) == 16
    assert {round(row["yaw_deg"]) for row in samples} == set(range(0, 360, 10))
    assert {row["release_tilt_deg"] for row in samples} == {0, -10, 10, -15, 15}
    points_eef = np.array([[x, y, z - .32] for x in (-.0225, .0225)
                           for y in (-.0225, .0225) for z in (.3, .345)])
    heights = poses[:, 2, :3] @ points_eef.T + poses[:, 2, 3:4]
    np.testing.assert_allclose(heights.min(axis=1), .020)
    angles = np.rad2deg(np.arccos(np.clip(poses[:, 2, 2], -1, 1)))
    np.testing.assert_allclose(angles, [abs(row["release_tilt_deg"]) for row in samples], atol=2e-6)


def test_finger_clearance_cannot_raise_tabletop_release():
    with pytest.raises(ValueError, match="release_height_exceeds_allowance"):
        candidates(table(), gripper_vertices=np.array([[0., 0., -.15]]))


def test_box_smaller_than_payload_cannot_place_only_its_center():
    with pytest.raises(ValueError,match='no_observed_table_site'):
        candidates(table(.015))


def test_convex_hull_does_not_bridge_disconnected_narrow_supports():
    surface=table()
    strips=surface[(abs(surface[:,0])>=.075)]
    with pytest.raises(ValueError,match='no_observed_table_site'):
        candidates(strips)


def test_centered_placement_uses_support_center_between_grid_sites():
    offset = np.array([.021, -.019, 0.])
    support = table() + offset
    points = np.array([[x, y, z] for x in (-.0225, .0225)
                      for y in (-.0225, .0225) for z in (.3, .345)])
    held_pose = np.eye(4)
    held_pose[2, 3] = .32
    attachment = {"spheres": np.array([[0, 0, 0, .04]]), "T_eef_object": np.eye(4)}
    up = np.array([0., 0., 1.])
    poses, _, geometry = placement_candidates(
        support, points, held_pose, attachment, up, .005, support_normal=up,
        target_points=support, center_on_support=True,
    )
    assert geometry["center_on_support"]
    bottom_center_eef = np.array([0., 0., -.02])
    projected = poses[:, :2, :3] @ bottom_center_eef + poses[:, :2, 3]
    np.testing.assert_allclose(projected, np.tile(offset[:2], (len(poses), 1)), atol=1e-8)
    with pytest.raises(ValueError, match="no_observed_table_site"):
        narrow = table(.015) + offset
        placement_candidates(narrow, points, held_pose, attachment, up, .005,
                             support_normal=up, target_points=narrow, center_on_support=True)


def test_centered_placement_aligns_bottom_when_upper_profile_is_asymmetric():
    offset = np.array([.017, -.019, 0.])
    support = table(.12) + offset
    bottom = np.array([[x, y, .3] for x in (-.025, .025) for y in (-.02, .02)])
    upper = np.array([[x, y, .35] for x in (-.02, .06) for y in (-.04, .04)])
    pose = np.eye(4)
    attachment = {"spheres": np.array([[.02, 0, .33, .04]]), "T_eef_object": np.eye(4)}
    up = np.array([0., 0., 1.])
    placements, _, _ = placement_candidates(
        support, np.vstack((bottom, upper)), pose, attachment, up, .005,
        support_normal=up, target_points=support, center_on_support=True,
    )
    # The lower center is fixed in XY even though the complete shell is asymmetric.
    bottom_center = bottom.mean(axis=0)
    projected = placements[:, :2, :3] @ bottom_center + placements[:, :2, 3]
    np.testing.assert_allclose(projected, np.tile(offset[:2], (len(projected), 1)), atol=1e-8)
