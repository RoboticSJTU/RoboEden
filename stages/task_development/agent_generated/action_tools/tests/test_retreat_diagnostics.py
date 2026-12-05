"""Retreat diagnostics preserve trajectory data without shadowing the output path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from roboeden_action_tools.motion import upward_cone_directions
from roboeden_action_tools.place_planning import plan_empty_retreat


class RetreatDiagnosticsTest(unittest.TestCase):
    def test_success_and_failure_write_npz(self):
        start = np.zeros(9)
        scene = np.zeros((2, 3))
        for succeeds in (True, False):
            path = np.stack([start, start + .01])
            directions = upward_cone_directions(np.eye(3))
            mp = SimpleNamespace(
                filter_self_from_pointcloud=lambda *a, **k: scene,
                prepare_context=lambda **k: object(),
                eefk=lambda q: np.eye(4)[None],
                ik_track=lambda *a, **k: SimpleNamespace(
                    valid_indices=np.array([[72, 0]] if succeeds else [], dtype=int),
                    trajectories=np.tile(path, (73, 1, 1, 1)),
                    failure_reasons=np.array([] if succeeds else ['state_collision'])),
            )
            with self.subTest(succeeds=succeeds), TemporaryDirectory() as temporary:
                output = Path(temporary) / 'retreat.npz'
                result, info = plan_empty_retreat(
                    SimpleNamespace(motion_planning=mp), start, scene,
                    lift_m=.12, motion={'track_spacing_m': .01}, up=np.array([0.,0.,1.]),
                    directions=directions, num_seeds=1, point_radius=.002, query_radius_range=None, directory=output)
                with np.load(output) as saved:
                    self.assertEqual(saved['retreat_path'].shape, (2 if succeeds else 0, 9))
                    exits = saved['targets'][:, -1, :3, 3]
                    self.assertEqual(len(exits), 73)
                    np.testing.assert_allclose(np.linalg.norm(exits, axis=1), .12)
                    np.testing.assert_allclose(exits[:, 2] / .12, np.cos(np.deg2rad([0] + [10]*36 + [15]*36)))
                    self.assertEqual(info['seed_batches'], [1])
                    if succeeds:
                        np.testing.assert_allclose(info['direction_root'], exits[72] / .12)
                self.assertEqual(result is not None, succeeds)


def test_exit_batch_routes_seeds_directions_and_retains_rank():
    from roboeden_action_tools.exit_batch import select_exit
    from roboeden_action_tools.timing import Timings
    dirs = upward_cone_directions(np.eye(3))
    calls = []
    def solve(targets, starts, *, group_contexts, num_retries):
        calls.append((len(starts), num_retries))
        np.testing.assert_array_equal(starts[:, 0], group_contexts)
        assert len(targets) == len(starts) and targets.shape[1:] == (6, 4, 4)
        reasons = np.full((len(starts), num_retries), "joint_step", dtype="<U20")
        reasons[starts[:, 0] == 0] = "start_collision"
        good = np.array([[73, 2]]) if num_retries == 12 else np.empty((0, 2), int)
        return SimpleNamespace(valid_indices=good, failure_reasons=reasons,
                               trajectories=np.zeros((len(starts), num_retries, 7, 3)))
    mp = SimpleNamespace(eefk=lambda q: np.tile(np.eye(4), (len(q), 1, 1)), ik_track=solve)
    chosen, info = select_exit(mp, list(range(7)), lambda i: (np.array([i, 0, 0]), i, str(i)),
                               dirs, .12, .02, width=4, timing=Timings(), label="test")
    assert calls == [(292, 1), (219, 12)]
    assert chosen[0] == chosen[2] == 2 and chosen[3] == "2"
    assert info["seed_batches"] == [1, 12]


def test_release_fork_represents_exact_rebuild_and_does_not_edit_other_endpoints():
    from roboeden_action_tools.place_planning import _release_context
    base = np.arange(12, dtype=np.float32).reshape(4, 3)
    # Include a duplicate new point: row identity, not nearest-neighbor matching.
    placed = np.stack([base[0], base[2] + 10, base[1]])
    class MP:
        def filter_self_from_pointcloud(self, scene, q, *, point_radius, return_indices=False):
            ids = np.array([0, 2, 3, 4, 6] if q == 1 else [1, 3, 5])
            return ids if return_indices else scene[ids]
        def fork_context(self, ctx, *, attachment):
            assert attachment is None
            return [ctx[0].copy()]
        def update_pointcloud(self, ctx, *, remove_ids, add_points):
            ctx[0] = np.vstack([np.delete(ctx[0], remove_ids, axis=0), add_points])
        def prepare_context(self, *, pointcloud, **kwargs):
            return [pointcloud.copy()]
    source = [base.copy()]
    env = SimpleNamespace(pointcloud=base, updatable_pointcloud=True, query_radius_range=(.001,.2))
    forks = [_release_context(MP(), env, source, placed, q, .002) for q in (1, 2)]
    env.updatable_pointcloud = False
    for q, fork in enumerate(forks, 1):
        rebuilt = _release_context(MP(), env, source, placed, q, .002)
        np.testing.assert_array_equal(fork[0], rebuilt[0])
    np.testing.assert_array_equal(source[0], base)
