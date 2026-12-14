"""Public point-batch edits preserve collision/segment and snapshot semantics."""
from pathlib import Path

import numpy as np
import pytest

from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning import PointcloudUpdateResult

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope='module')
def mp():
    return RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real').motion_planning


def test_batch_add_remove_duplicates_and_empty_cloud(mp):
    q = mp.configuration(mp.limits.mean(axis=1))
    sphere = mp.native.fk(q)[0]
    center = [sphere.x, sphere.y, sphere.z]
    context = mp.prepare_context(pointcloud=np.empty((0, 3)), updatable_pointcloud=True)
    assert mp.validate(q, context=context)
    result = mp.update_pointcloud(context, add_points=[center, center, [8, 8, 8]])
    assert isinstance(result, PointcloudUpdateResult)
    np.testing.assert_array_equal(result.added_ids, [0, 1, 2])
    assert result.active_points == 3 and result.removed_count == 0
    assert result.affected_leaves == 1 and result.total_nanoseconds >= result.native_nanoseconds > 0
    assert result.recovered_leaves == 0
    assert not result.added_ids.flags.writeable
    assert not mp.validate(q, context=context)
    mp.update_pointcloud(context, remove_ids=[0])
    assert not mp.validate(q, context=context)  # Equal point 1 still exists.
    result = mp.update_pointcloud(context, remove_ids=[1, 2], add_points=[[9, 9, 9]])
    np.testing.assert_array_equal(result.added_ids, [3])
    assert result.active_points == 1 and result.removed_count == 2
    assert mp.validate(q, context=context)
    result = mp.update_pointcloud(context, remove_ids=[3])
    assert result.active_points == 0
    assert mp.validate(q, context=context)
    noop = mp.update_pointcloud(context)
    assert noop.affected_leaves == 0 and noop.active_points == 0 and not len(noop.added_ids)


@pytest.mark.parametrize('payload', [False, True])
def test_mixed_batches_match_rebuilt_state_and_motion_queries(mp, payload):
    rng = np.random.default_rng(21245)
    q = mp.configuration(mp.limits.mean(axis=1))
    states = np.repeat(q[None], 33, axis=0)
    states[:, :7] += rng.uniform(-.1, .1, (len(states), 7))
    sphere = mp.native.fk(q)[-1]
    cloud = rng.uniform(-.5, .5, (129, 3)).astype('f4')
    active = {i: p for i, p in enumerate(cloud)}
    attachment = dict(spheres=[[0, 0, .2, .02]], T_eef_object=np.eye(4)) if payload else None
    geometry = dict(attachment=attachment, query_radius_range=(.001, .3), point_radius=.002)
    context = mp.prepare_context(pointcloud=cloud, updatable_pointcloud=True, **geometry)
    for step in range(5):
        removed = list(active)[::7]
        added = np.array([[sphere.x, sphere.y, sphere.z], [4+step, 4, 4]], 'f4')
        result = mp.update_pointcloud(context, remove_ids=removed, add_points=added)
        assert 0 <= result.recovered_leaves <= result.affected_leaves
        for i in removed: del active[i]
        active.update(zip(result.added_ids.tolist(), added))
        rebuilt = mp.prepare_context(pointcloud=np.asarray(list(active.values())), **geometry)
        np.testing.assert_array_equal(mp.validate(states, context=context), mp.validate(states, context=rebuilt))
        np.testing.assert_array_equal(mp.validate_motions(states, states[::-1], context=context),
                                      mp.validate_motions(states, states[::-1], context=rebuilt))


def test_invalid_batch_rejects_additions_and_preserves_ids(mp):
    context = mp.prepare_context(pointcloud=[[8, 8, 8]], updatable_pointcloud=True)
    for ids in ([0, 0], [1], [-1], [0.0], [True], [[0]], [2**32], [0, 999]):
        with pytest.raises(ValueError):
            mp.update_pointcloud(context, remove_ids=ids, add_points=[[9, 9, 9]])
    for points in ([[np.nan, 0, 0]], [[np.inf, 0, 0]], [1, 2, 3], np.empty((0, 4))):
        with pytest.raises(ValueError):
            mp.update_pointcloud(context, remove_ids=[0], add_points=points)
    result = mp.update_pointcloud(context, remove_ids=[0], add_points=[[9, 9, 9]])
    np.testing.assert_array_equal(result.added_ids, [1])
    with pytest.raises(ValueError): mp.update_pointcloud(context, remove_ids=[0])
    with pytest.raises(ValueError): mp.update_pointcloud(context, remove_ids=[1, 1])
    assert mp.update_pointcloud(context).active_points == 1


def test_context_ownership_static_rejection_and_independent_snapshot(mp):
    with pytest.raises(ValueError): mp.prepare_context(updatable_pointcloud=True)
    with pytest.raises(TypeError): mp.prepare_context(pointcloud=[], updatable_pointcloud=1)
    static = mp.prepare_context(pointcloud=[[8, 8, 8]])
    with pytest.raises(ValueError): mp.update_pointcloud(static, remove_ids=[0])
    other = RobotRegistry(ROOT/'runtime/resources/robots').robot('fr3_real').motion_planning
    with pytest.raises(ValueError): other.update_pointcloud(static)
    source = mp._make_environment(pointcloud=[[8, 8, 8]], updatable_pointcloud=True)
    a, b = mp.native.CollisionContext(source), mp.native.CollisionContext(source)
    q = mp.configuration(mp.limits.mean(axis=1))
    sphere = mp.native.fk(q)[0]
    a.update_pointcloud([0], [[sphere.x, sphere.y, sphere.z]])
    assert not a.validate(q[None])[0]
    assert b.validate(q[None])[0]  # Explicitly copied snapshots remain independent.


def test_validation_waits_for_context_mutation_lock(mp, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    context=mp.prepare_context(pointcloud=[[8,8,8]],updatable_pointcloud=True)
    q=mp.configuration(mp.limits.mean(axis=1))
    entered,started=Event(),Event()
    original=mp._validate
    def observed(*args):
        entered.set()
        return original(*args)
    def query():
        started.set()
        return mp.validate(q,context=context)
    monkeypatch.setattr(mp,'_validate',observed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with mp._lock:
            future=pool.submit(query)
            assert started.wait(2)
            assert not entered.wait(.05)
            mp.update_pointcloud(context,remove_ids=[0])
        assert future.result(timeout=2) and entered.is_set()
