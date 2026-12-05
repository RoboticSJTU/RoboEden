"""Contact-first descent keeps payload/support policy and execution joins."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roboeden_action_tools import place_planning as pp
from roboeden_action_tools.timing import Timings


@pytest.mark.parametrize('normal', [[0., 0., 1.], [.6, 0., .8]])
def test_contact_path_solves_outward_but_returns_descent(normal):
    normal = np.array(normal)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[:, :3, :3] = Rotation.from_euler('xyz', [[.3, .5, -.2], [-.8, .2, 1.]]).as_matrix()
    poses[:, :3, 3] = [[.2, -.3, .1], [.4, .7, .2]]
    gaps, source = np.array([.08, .04]), np.array([1, 0])
    states = np.c_[poses[source, :3, 3], [.015, .025]]
    calls = []
    def solve(targets, **kwargs):
        calls.append(targets.copy())
        return NS(solutions=targets[:, None, :3, 3], converged=np.ones((2, 1), bool))
    mp = NS(limits=np.array([[-2., 2.]]*3), ik_kinematics=solve)
    info = {}
    paths, valid = pp._contact_paths(mp, poses, source, states, gaps, normal,
        arm=[0, 1, 2], motion={'track_spacing_m': .01}, timing=Timings(), diagnostics=info)
    assert valid.all() and len(calls) == 8
    for i, path in enumerate(paths):
        np.testing.assert_allclose(path[0, :3], poses[source[i], :3, 3] + gaps[source[i]]*normal)
        np.testing.assert_array_equal(path[-1], states[i])
        np.testing.assert_array_equal(path[:, 3], states[i, 3])
        np.testing.assert_allclose(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1), gaps[source[i]]/8)
        np.testing.assert_array_equal(calls[-1][i, :3, :3], poses[source[i], :3, :3])
    assert info['contact_solve_direction'] == 'contact_to_hover'
    assert info['contact_execution_direction'] == 'hover_to_contact'


@pytest.mark.parametrize('failure', ['convergence', 'limits', 'joint_step'])
def test_contact_path_rejects_invalid_reverse_solution(failure):
    state = np.array([[0., 0., 0., .02]])
    solved = np.array([[[0., 0., .01]]])
    if failure == 'limits':
        solved[0, 0, 0] = 2.
    if failure == 'joint_step':
        solved[0, 0, 0] = .3
    mp = NS(limits=np.array([[-1., 1.]]*3), ik_kinematics=lambda *a, **kw:
            NS(solutions=solved, converged=np.array([[failure != 'convergence']])))
    paths, valid = pp._contact_paths(mp, np.eye(4)[None], np.array([0]), state,
        np.array([.08]), np.array([0., 0., 1.]), arm=[0, 1, 2],
        motion={'track_spacing_m': .01}, timing=Timings(), diagnostics={})
    assert not valid.any()
    assert len(paths[0]) == 1


class PlacementPlanning:
    ik_joint_names = ('x', 'y', 'z')
    limits = np.array([[-2., 2.]]*3)

    def __init__(self, *, payload_block=False, hover_block=False, segment_block=None):
        self.payload_block = payload_block
        self.hover_block = hover_block
        self.segment_block = segment_block
        self.calls = []
        self.validations = []

    def fork_context(self, context, **kwargs):
        assert context == 'full' and kwargs == {'attachment': None}
        return 'robot'

    def prepare_context(self, **kwargs):
        # Only support-plane points are absent from this context; other
        # geometry and the original held attachment are retained.
        np.testing.assert_array_equal(kwargs['pointcloud'], [[.8, .8, .5]])
        assert kwargs['attachment']['kind'] == 'payload'
        return 'payload_contact'

    def ik(self, targets, **kwargs):
        self.calls.append('contact_ik')
        assert kwargs['context'] == 'robot'
        assert kwargs['gripper'] == {'finger': .02}
        np.testing.assert_allclose(targets[:, 2, 3], .1)
        states = np.c_[targets[:, :3, 3], [.02, .02]]
        # Two valid arm branches of the first pose. Nearest is payload-invalid;
        # branch selection must happen after that contact check.
        rows = np.vstack([states[0], states[0], states[1]])
        rows[1, 1] += .0005
        indices = np.array([[0, 0], [0, 1], [1, 0]])
        converged = np.array([[True, True], [True, False]])
        solutions = np.zeros((2, 2, 4))
        solutions[indices[:, 0], indices[:, 1]] = rows
        return NS(valid_solutions=rows, valid_indices=indices, solutions=solutions,
                  ik=NS(converged=converged), within_limits=converged.copy(),
                  collision_checked=converged.copy(), collision_free=converged.copy())

    def validate(self, states, *, context):
        self.validations.append((context, states.copy()))
        if context == 'payload_contact':
            assert len(states) == 3
            return np.zeros(3, bool) if self.payload_block else np.array([False, True, True])
        assert context == 'full'
        np.testing.assert_allclose(states[:, 2], [.18, .14])
        return np.full(len(states), not self.hover_block)

    def ik_kinematics(self, targets, **kwargs):
        self.calls.append('reverse_step')
        # Preserve the selected contact branch's small y offset.
        solved = targets[:, :3, 3].copy()
        solved[:, 1] = kwargs['retry_configs'][:, 0, 1]
        return NS(solutions=solved[:, None], converged=np.ones((len(solved), 1), bool))

    def validate_motions(self, starts, goals, *, context, check_starts):
        assert context in ('robot', 'payload_contact')
        assert check_starts is False  # Both solved hovers had full-state checks.
        self.calls.append('segments_' + context)
        # Motion arrays must be in execution order: down, then open fingers.
        assert np.all(np.diff(goals[:, 2])[np.diff(goals[:, 0]) == 0] <= 1e-8)
        assert np.count_nonzero(goals[:, 3] == .04) == 2
        assert np.all(goals[:, 3] >= starts[:, 3])
        return np.full(len(starts), context != self.segment_block)

    def plan_trajectory(self, q, states, **kwargs):
        self.calls.append('transit')
        assert 'segments_robot' in self.calls and 'segments_payload_contact' in self.calls
        assert kwargs['context'] == 'full' and kwargs['lock_joints'] == ['finger']
        self.goals = states.copy()
        return NS(trajectories=[np.stack([q, s]) for s in states],
                  goal_indices=np.arange(len(states)), statuses=['success']*len(states))

    def eefk(self, joints):
        poses = np.repeat(np.eye(4)[None], len(joints), axis=0)
        poses[:, :3, 3] = joints[:, :3]
        return poses


@pytest.fixture
def place(monkeypatch, tmp_path):
    def run(**kwargs):
        mp = PlacementPlanning(**kwargs)
        q = np.array([0., 0., .4, .02])
        robot = NS(motion_planning=mp, joint_names=('x', 'y', 'z', 'finger'),
                   get_parameters=lambda: {'gripper_joint_names': ['finger'],
                       'gripper': {'open': {'finger': .04}}})
        snapshot = NS(joints=q, configuration=NS(configuration=q), T_world_root=np.eye(4),
                      T_root_eef=mp.eefk(q[None])[0], observation_id='test:0')
        points = np.array([[0., 0., 0.], [.8, .8, .5]])
        env = NS(raw_pointcloud=points, pointcloud=points, context='full', metrics={},
                 query_radius_range=(.001, .1), derive=lambda *a, **kw: env)
        payload = dict(object_points=np.array([[0., 0., .3]]), attachment={'kind': 'payload'},
                       cluster_points=np.array([[0., 0., .3]]), T_root_eef=snapshot.T_root_eef)
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[:, :3, 3] = [[.2, 0., .1], [.4, 0., .1]]
        monkeypatch.setattr(pp, 'placement_candidates', lambda *a, **kw: (poses, np.array([.08, .04]),
            {'table_plane': [0., 0., 1., 0.], 'samples': [{'site_index': 0}, {'site_index': 1}]}))
        retreat_starts = []
        mp.filter_self_from_pointcloud = lambda scene, start, **kw: scene
        prepare_context = mp.prepare_context
        mp.prepare_context = lambda **kw: prepare_context(**kw) if 'attachment' in kw else 'retreat'
        def retreat(mp, ranked, prepare, *args, **kw):
            start, ctx, data = prepare(ranked[0])
            retreat_starts.append(start.copy())
            assert start[-1] == .04
            return (ranked[0], np.stack([start, start]), ctx, data), {"batches": []}
        monkeypatch.setattr(pp, 'select_exit', retreat)
        config = tmp_path / 'config.toml'
        config.write_text('[motion_planning]\npoint_radius_m=0.002\n')
        plan, info = pp.plan_placement(robot, snapshot, config_path=config,
            motion={'track_spacing_m': .01}, environment=env, payload=payload)
        return plan, info, mp, retreat_starts
    return run


def test_contact_first_keeps_collision_scopes_and_connects_solved_hover(place):
    plan, info, mp, retreat = place()
    assert info['contact_endpoint_payload_rejected'] == 1
    assert info['contact_ik_counts'] == dict(converged=3, within_limits=3, collision_checked=3, collision_free=3)
    assert info['contact_solve_direction'] == 'contact_to_hover'
    assert [c for c, _ in mp.validations] == ['payload_contact', 'full']
    np.testing.assert_array_equal(plan['transit'][-1], plan['descent'][0])
    np.testing.assert_allclose(plan['descent'][-1, :3], [.2, .0005, .1])
    np.testing.assert_array_equal(plan['descent'][:, 3], .02)
    np.testing.assert_array_equal(retreat[0][:3], plan['descent'][-1, :3])
    assert plan['contact_context'] == 'robot'
    assert plan['contact_payload_context'] == 'payload_contact'
    assert plan['transit_context'] == 'full'


@pytest.mark.parametrize('options', [dict(payload_block=True), dict(hover_block=True),
                                    dict(segment_block='robot'), dict(segment_block='payload_contact')])
def test_contact_hover_and_segment_rejections_never_reach_transit(place, options):
    plan, info, mp, retreat = place(**options)
    assert plan is None and not retreat
    assert 'transit' not in mp.calls
    if options.get('payload_block'):
        assert 'reverse_step' not in mp.calls
