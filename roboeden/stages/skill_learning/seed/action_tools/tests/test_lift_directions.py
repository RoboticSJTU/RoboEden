"""A blocked vertical lift may use a checked, attached-payload tilted track."""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboeden_action_tools.lift_planning import plan_lift
from roboeden_action_tools.motion import upward_cone_directions


@pytest.mark.parametrize("valid_groups", [[0, 72], [72], []])
def test_lift_batch_in_world_frame(valid_groups):
    basis = Rotation.from_euler("xyz", [.4, -.3, .8]).as_matrix()
    directions = upward_cone_directions(basis)
    eef = np.eye(4)
    eef[:3, :3] = Rotation.from_euler("xyz", [.1, .3, -.6]).as_matrix()
    eef[:3, 3] = [.12, -.19, .28]
    start = np.array([.4, -.19])
    attachment, context = object(), object()
    mp = Mock()
    mp.prepare_context.return_value = context
    mp.eefk.return_value = eef[None]
    paths = np.arange(73 * 13 * 2).reshape(73, 1, 13, 2)
    mp.ik_track.return_value = SimpleNamespace(
        valid_indices=np.array([(g, 0) for g in valid_groups], dtype=int).reshape(-1, 2),
        trajectories=paths, failure_reasons=np.empty((73, 1), dtype=str),
    )
    cloud = np.array([[.1, -.02, .3]])
    plan, info = plan_lift(SimpleNamespace(motion_planning=mp), start, cloud, attachment,
                          distance_m=.12, track_spacing_m=.01, directions=directions,
                          point_radius=.002, query_radius_range=None)
    mp.prepare_context.assert_called_once_with(pointcloud=cloud, point_radius=.002,
                                              query_radius_range=None, attachment=attachment)
    assert [c.kwargs["num_retries"] for c in mp.ik_track.call_args_list] == ([1] if valid_groups else [1, 12])
    tracks, seed = mp.ik_track.call_args.args
    assert seed is start and mp.ik_track.call_args.kwargs["context"] is context
    assert tracks.shape == (73, 12, 4, 4)
    np.testing.assert_allclose(tracks[:, :, :3, :3], np.broadcast_to(eef[:3, :3], (73, 12, 3, 3)))
    offsets = (tracks[:, :, :3, 3] - eef[:3, 3]) @ basis.T
    rays = offsets[:, -1] / .12
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.)
    np.testing.assert_allclose(rays[:, 2], np.cos(np.deg2rad([0] + [10]*36 + [15]*36)))
    np.testing.assert_allclose(offsets, rays[:, None, :] * np.arange(1, 13)[None, :, None] * .01, atol=1e-8)
    for ring in (rays[1:37], rays[37:]):
        azimuth = np.unwrap(np.arctan2(ring[:, 1], ring[:, 0]))
        np.testing.assert_allclose(np.rad2deg(np.diff(azimuth)), 10.)
    if valid_groups:
        np.testing.assert_array_equal(plan["path"], paths[valid_groups[0], 0])
        np.testing.assert_array_equal(info["direction_root"], directions[valid_groups[0]])
    else:
        assert plan is None and info["reason"] == "no_lift_path"


def test_zero_lift_keeps_grasp_endpoint():
    mp = Mock()
    start = np.array([.12, .6])
    plan, info = plan_lift(SimpleNamespace(motion_planning=mp), start, [], {},
                          distance_m=0, directions=upward_cone_directions(np.eye(3)),
                          track_spacing_m=.01, point_radius=.002, query_radius_range=None)
    mp.ik_track.assert_not_called()
    np.testing.assert_array_equal(plan["path"], start[None])
    assert info["distance_m"] == 0


def test_native_attached_lift():
    import os
    import tomllib
    from pathlib import Path
    from roboeden_action_tools.motion import motion_settings
    if os.environ.get("ROBOEDEN_RUN_NATIVE_TESTS") != "1":
        pytest.skip("Enable CUDA/native planning tests")
    from roboeden_robot import RobotRegistry
    root = Path(__file__).resolve().parents[6]
    robot = RobotRegistry(root / "runtime/resources/robots",
                          native_dir=os.environ.get("ROBOEDEN_VAMP_NATIVE_DIR")).robot("fr3_real")
    mp = robot.motion_planning
    start = mp.configuration(mp.limits.mean(axis=1))
    attachment = dict(spheres=np.array([[0., 0., .02, .01]]), T_eef_object=np.eye(4))
    low, high = mp.native.min_max_radii()
    spacing = motion_settings(tomllib.loads((root / "runtime/libraries/config.toml").read_text()))["track_spacing_m"]
    plan, info = plan_lift(robot, start, np.empty((0, 3)), attachment, distance_m=.12,
                          directions=upward_cone_directions(np.eye(3)), track_spacing_m=spacing,
                          point_radius=.002, query_radius_range=(min(low, .01), max(high, .01)))
    assert plan is not None, info
    path = plan["path"]
    assert len(path) == 1 + int(np.ceil(.12 / spacing))
    poses = mp.eefk(path)
    np.testing.assert_array_equal(path[0], start.astype(path.dtype))
    delta = poses[-1, :3, 3] - poses[0, :3, 3]
    np.testing.assert_allclose(delta, .12 * np.array(info["direction_root"]), atol=.0011)
    np.testing.assert_allclose(poses[-1, :3, :3], poses[0, :3, :3], atol=.011)
    assert mp.validate_motions(path[:-1], path[1:], context=plan["context"]).all()


@pytest.mark.parametrize("failure, budgets", [("ik_not_converged", [1, 12]), ("start_collision", [1])])
def test_exit_reseeding_uses_same_targets_and_collision_context(failure, budgets):
    from roboeden_action_tools.motion import track_exit_directions
    targets, start, context = object(), object(), object()
    invalid = SimpleNamespace(valid_indices=[], failure_reasons=np.array([[failure]]))
    feasible = SimpleNamespace(valid_indices=[[0, 5]])
    mp = Mock()
    mp.ik_track.side_effect = [invalid, feasible]
    result, attempts = track_exit_directions(mp, targets, start, context)
    assert attempts == budgets and result is (feasible if len(budgets) == 2 else invalid)
    assert [call.kwargs["num_retries"] for call in mp.ik_track.call_args_list] == budgets
    for call in mp.ik_track.call_args_list:
        assert call.args == (targets, start) and call.kwargs["context"] is context
