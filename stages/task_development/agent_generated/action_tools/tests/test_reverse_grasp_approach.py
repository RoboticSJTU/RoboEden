"""Reverse approach geometry and planning orchestration without robot commands."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboeden_action_tools import grasp_planning as gp


@pytest.mark.parametrize('steps', [1, 8, 9])
def test_reverse_grid_preserves_pose_spacing_and_frames(steps):
    contact = np.repeat(np.eye(4)[None], 2, axis=0)
    contact[:, :3, :3] = Rotation.from_euler('xyz', [[.3, -.5, 1.2], [-.8, .4, -.2]]).as_matrix()
    contact[:, :3, 3] = [[.2, -.4, .8], [-.3, .7, .1]]
    pre = contact.copy()
    pre[:, :3, 3] -= .08 * contact[:, :3, 2]
    before = contact.copy(), pre.copy()
    reverse = gp._reverse_approach_targets(contact, pre, steps)
    full = np.concatenate([contact[:, None], reverse], axis=1)
    forward = full[:, ::-1]
    np.testing.assert_allclose(forward[:, 0], pre)
    np.testing.assert_allclose(forward[:, -1], contact)
    np.testing.assert_allclose(np.linalg.norm(np.diff(full[:, :, :3, 3], axis=1), axis=-1), .08/steps)
    np.testing.assert_allclose(full[:, :, :3, :3], np.repeat(contact[:, None, :3, :3], steps+1, axis=1))
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('xyz', [.8, .7, -.6]).as_matrix()
    transform[:3, 3] = [-.4, .9, .2]
    np.testing.assert_allclose(gp._reverse_approach_targets(transform @ contact, transform @ pre, steps),
                               transform @ reverse)
    np.testing.assert_array_equal(contact, before[0])
    np.testing.assert_array_equal(pre, before[1])


class FakePlanning:
    ik_joint_names = ('x', 'y', 'z')

    def __init__(self, context, *, ik_ids=(0, 1, 2), track_rows=None, transit_goals=None):
        self.context = context
        self.ik_ids = ik_ids
        self.track_rows = track_rows
        self.transit_goals = transit_goals
        self.calls = []
        self.paths = None

    def ik(self, targets, **kwargs):
        self.calls.append('ik')
        assert self.calls.count('ik') == 1, 'Do not solve independent pregrasp IK'
        assert kwargs['context'] is self.context
        assert kwargs['gripper'] == {'finger': .04}
        assert kwargs['num_retries'] == 8
        indices, states = [], []
        for i in self.ik_ids:
            for branch in range(2):
                state = np.r_[targets[i, :3, 3], .04]
                state[1] += branch * .0001
                indices.append((i, branch))
                states.append(state)
        return NS(valid_indices=np.asarray(indices, dtype=int).reshape(-1, 2),
                  valid_solutions=np.asarray(states).reshape(-1, 4))

    def ik_track(self, targets, starts, **kwargs):
        self.calls.append('track')
        assert 'transit' not in self.calls
        assert kwargs['context'] is self.context
        assert kwargs['num_retries'] == 1
        assert kwargs['max_joint_step'] == .35
        np.testing.assert_array_equal(kwargs['retry_configs'], starts[:, None, :3])
        np.testing.assert_array_equal(starts[:, 3], .04)
        assert targets.shape[1] == 8
        np.testing.assert_allclose(targets[:, -1, :3, 3], starts[:, :3] - [0, 0, .08], atol=.00011)
        # Mimic a converged FK offset at pregrasp; transit must use solved q,
        # not an independent IK or an ideal Cartesian endpoint.
        self.paths = np.concatenate([starts[:, None],
            np.concatenate([targets[:, :, :3, 3], np.full((*targets.shape[:2], 1), .04)], axis=2)], axis=1)
        self.paths[:, -1, 0] += .0002
        rows = list(range(len(starts))) if self.track_rows is None else list(self.track_rows)
        self.valid_rows = rows
        return NS(valid_indices=np.array([(i, 0) for i in rows], dtype=int).reshape(-1, 2),
                  valid_trajectories=self.paths[rows])

    def plan_trajectory(self, start, goals, **kwargs):
        self.calls.append('transit')
        assert self.calls[-2] == 'track'
        assert kwargs['context'] is self.context
        assert kwargs['lock_joints'] == ('finger',)
        np.testing.assert_array_equal(goals, self.paths[self.valid_rows, -1])
        selected = list(range(len(goals))) if self.transit_goals is None else list(self.transit_goals)
        self.goals = goals
        return NS(goal_indices=np.asarray(selected, dtype=int),
                  trajectories=[np.stack([start, goals[i]]) for i in selected])

    def eefk(self, joints):
        poses = np.repeat(np.eye(4)[None], len(joints), axis=0)
        poses[:, :3, 3] = joints[:, :3]
        return poses


@pytest.fixture
def run_plan(monkeypatch):
    def run(**options):
        context = object()
        mp = FakePlanning(context, **options)
        q = np.array([0., 0., 0., .04])
        robot = NS(motion_planning=mp, joint_names=('x', 'y', 'z', 'finger'),
                   get_parameters=lambda: {'gripper_joint_names': ['finger'], 'gripper': {}},
                   gripper_root_poses=lambda *a, **kw: np.eye(4)[None])
        snap = NS(owner=robot, images={'wrist': NS(depth=np.ones((1, 1)))}, joints=q,
                  configuration=NS(configuration=q), T_world_root=np.eye(4), T_root_eef=np.eye(4),
                  observation_id='test:0')
        points = np.array([[0., 0., .02]])
        env = NS(raw_pointcloud=points, pointcloud=points, context=context,
                 query_radius_range=(.001, .1), metrics={}, derive=lambda *a, **kw: env)
        attachment = {'spheres': np.array([[0., 0., 0., .01]]), 'T_eef_object': np.eye(4)}
        monkeypatch.setattr(gp, '_observed_geometry', lambda *a, **kw: (env, points, attachment))
        monkeypatch.setattr(gp, '_contact_candidates', lambda *a, **kw: {i: np.array([.02]) for i in range(3)})
        lift_starts = []
        mp.fork_context = lambda context, **kwargs: 'lift'
        def lift(mp, ranked, prepare, *args, **kwargs):
            start, ctx, attached = prepare(ranked[0])
            lift_starts.append(start.copy())
            return (ranked[0], np.stack([start, start]), ctx, attached), {}
        monkeypatch.setattr(gp, 'select_exit', lift)
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, :3, 3] = [[.2, 0, .3], [.4, 0, .3], [.6, 0, .3]]
        provider = lambda *a: (poses, np.array([1., 3., 2.]),
                              [{'camera_id': 'wrist', 'index': i} for i in range(3)], {})
        monkeypatch.setattr(gp, "_view_candidates", provider)
        result, diagnostics = gp.plan_grasp(robot, None, snap, {'wrist': np.ones((1, 1), dtype=bool)},
            settings={'config_path': 'unused.toml', 'approach_m': .08, 'track_spacing_m': .01,
                      'point_radius_m': .002, 'grasp_orientation_weight': 0.},
            environment=env, object_points=points)
        return result, diagnostics, mp, lift_starts
    return run


def test_reuses_grasp_ik_reverses_path_and_joins_transit_and_lift(run_plan):
    plan, info, mp, lift = run_plan()
    assert mp.calls == ['ik', 'track', 'transit']
    assert info['selected']['candidate'] == 1
    assert info['tracking']['solve_direction'] == 'grasp_to_pregrasp'
    assert info['tracking']['execution_direction'] == 'pregrasp_to_grasp'
    np.testing.assert_array_equal(plan['approach'], mp.paths[0, ::-1])
    np.testing.assert_array_equal(plan['transit'][-1], plan['approach'][0])
    np.testing.assert_array_equal(lift[0], plan['approach'][-1])
    np.testing.assert_array_equal(plan['approach'][:, -1], .04)
    assert plan['approach'].flags.c_contiguous


def test_rejected_grasp_never_gets_tracked_and_sparse_ids_survive_transit(run_plan):
    plan, info, mp, _ = run_plan(ik_ids=(0, 2), track_rows=(1, 2), transit_goals=(1,))
    assert info['rejected']['grasp_ik'] == 1
    assert info['rejected']['approach_track'] == 2
    assert info['rejected']['transit_plan'] == 1
    assert info['selected']['candidate'] == 0
    assert info['selected']['source']['index'] == 0
    np.testing.assert_array_equal(plan['approach'], mp.paths[2, ::-1])
    np.testing.assert_array_equal(plan['transit'][-1], plan['approach'][0])


def test_failed_reverse_tracks_do_not_trigger_transit_or_lift(run_plan):
    plan, info, mp, lift = run_plan(track_rows=())
    assert plan is None and not lift
    assert mp.calls == ['ik', 'track']
    assert info['rejected']['approach_track'] == 6


def test_no_grasp_ik_means_no_track_or_transit(run_plan):
    plan, info, mp, lift = run_plan(ik_ids=())
    assert plan is None and not lift
    assert mp.calls == ['ik']
    assert info['rejected']['grasp_ik'] == 3


def test_unreachable_pregrasp_connection_does_not_trigger_lift(run_plan):
    plan, info, mp, lift = run_plan(transit_goals=())
    assert plan is None and not lift
    assert mp.calls == ['ik', 'track', 'transit']
    assert info['rejected']['transit_plan'] == 6
