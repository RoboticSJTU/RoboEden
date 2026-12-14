"""Native cross-goal RRTC: independent masks, shared deadlines and attachments."""
import os
from pathlib import Path
import time

import numpy as np
import pytest

from roboeden_robot import RobotRegistry

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def model():
    registry = RobotRegistry(ROOT / "runtime/resources/robots", native_dir=os.environ.get("ROBOEDEN_VAMP_NATIVE_DIR"))
    result = registry.robot("fr3_real").motion_planning
    assert hasattr(result.native, "rrtc_batch"), "Build a SIMD batch-planning binding first"
    return result


def environment(model, cloud=None, attachment=False):
    env = model.backend.Environment()
    if cloud is not None:
        env.add_pointcloud(np.asarray(cloud, dtype="f4").tolist(), .001, .3, .002)
    if attachment:
        transform = np.eye(4, dtype="f4")
        transform[2, 3] = .25
        obj = model.backend.Attachment(transform)
        obj.add_spheres([model.backend.Sphere([0, 0, 0], .012)])
        env.attach(obj)
    return env


def samples(model, n=64):
    rng = np.random.default_rng(7821)
    q = rng.uniform(model.limits[:, 0], model.limits[:, 1], (n, len(model.joint_names))).astype("f4")
    q[:, -2:] = [.04, .04]
    env = environment(model)
    return q[model.native.validate(q, env, True)]


def solve(model, start, goals, env=None, settings=None, budget=2., native=None, locked=()):
    native = native or model.native
    return native.rrtc_batch(start, np.asarray(goals, dtype="f4").tolist(),
                             env or environment(model), settings or model.backend.RRTCSettings(),
                             budget, native.xorshift(), list(locked))


def assert_paths(model, result, start, goals, env, native=None):
    native = native or model.native
    assert len(result.paths) == len(result.goal_indices)
    assert len(set(result.goal_indices)) == len(result.goal_indices)
    for path, index in zip(result.paths, result.goal_indices):
        q = np.asarray(path.numpy())
        np.testing.assert_allclose(q[0], start, atol=2e-6)
        np.testing.assert_allclose(q[-1], goals[index], atol=2e-6)
        assert result.statuses[index] == "success"
        assert path.validate(env)
        assert native.validate(q, env, True).all()


@pytest.mark.parametrize("n", [0, 1, 7, 8, 9, 17])
def test_direct_tail_and_goal_mapping(model, n):
    start = samples(model)[0]
    goals = np.tile(start, (n, 1))
    env = environment(model)
    result = solve(model, start, goals, env)
    assert result.statuses == ["success"] * n
    assert result.iterations == [0] * n
    assert sorted(result.goal_indices) == list(range(n))
    assert_paths(model, result, start, goals, env)
    if n:
        assert result.max_active_tasks == min(n, 8)
        assert result.max_active_lanes == 8
        assert result.simd_lane_checks > 0
        assert result.simd_batches > 0


@pytest.mark.parametrize("budget", [0., -1., np.inf, np.nan])
def test_invalid_budget(model, budget):
    q = samples(model)[0]
    with pytest.raises(ValueError, match="time_limit"):
        solve(model, q, [q], budget=budget)


def test_tiny_deadline_and_invalid_input(model):
    q = samples(model)[0]
    before = time.monotonic()
    result = solve(model, q, np.tile(q, (17, 1)), budget=1e-12)
    assert result.statuses == ["timed_out"] * 17
    assert not result.paths and result.nanoseconds > 0
    assert time.monotonic() - before < .5
    bad = q.copy(); bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        solve(model, q, [bad])
    bad = q.copy(); bad[0] = model.limits[0, 1] + .1
    result = solve(model, q, [q, bad, q])
    assert result.statuses == ["success", "invalid_goal", "success"]
    result = solve(model, bad, [q] * 3)
    assert result.statuses == ["invalid_start"] * 3


@pytest.mark.parametrize("attachment", [False, True])
def test_mixed_collision_goals_match_native_oracle(model, attachment):
    q = samples(model, 180)
    # A cloud at the held object's first-goal center exercises attachment-world
    # collision; without attachment it sits on a robot collision sphere.
    center = (np.asarray(model.native.eefk(q[0])) @ np.array([0, 0, .25, 1]))[:3] if attachment else np.array([
        model.native.fk(q[0])[-1].x, model.native.fk(q[0])[-1].y, model.native.fk(q[0])[-1].z])
    env = environment(model, [center, [3, 3, 3]], attachment)
    expected = model.native.validate(q, env, True)
    assert not expected[0] and expected.any()
    start = q[np.flatnonzero(expected)[0]]
    result = solve(model, start, q[:17], env, budget=.5)
    for i, valid in enumerate(expected[:17]):
        if not valid: assert result.statuses[i] == "invalid_goal"
        else: assert result.statuses[i] in {"success", "timed_out", "iteration_limit", "sample_limit"}
    assert_paths(model, result, start, q[:17], env)
    assert result.max_active_lanes == 8
    assert result.max_active_tasks == 8


def detour(model, locked=(), attachment=False):
    q = samples(model, 240)
    if locked:
        q[:, list(locked)] = q[0, list(locked)]
        q = q[model.native.validate(q, environment(model, attachment=attachment), True)]
    # Keep endpoints close so the obstacle forces a local detour.
    for goal in sorted(q[1:], key=lambda row: np.linalg.norm(row - q[0])):
        start = q[0]
        middle = (start + goal) / 2
        for sphere in model.native.fk(middle)[::16]:
            env = environment(model, [[sphere.x, sphere.y, sphere.z]], attachment)
            if model.native.validate(start, env, True) and model.native.validate(goal, env, True):
                path = model.native.Path(); path.append(start); path.append(goal)
                if not path.validate(env): return start, goal, env
    raise AssertionError("Detour fixture unavailable")


def test_non_direct_connect_and_iteration_exhaustion(model):
    start, goal, env = detour(model)
    settings = model.backend.RRTCSettings(); settings.range = .3
    result = solve(model, start, [goal] * 9, env, settings, 3.)
    assert result.paths
    assert any(i > 0 for i in result.iterations)
    assert all(len(path) > 2 for path in result.paths)
    assert_paths(model, result, start, [goal] * 9, env)
    settings.max_iterations = 0
    result = solve(model, start, [goal] * 9, env, settings)
    assert result.statuses == ["iteration_limit"] * 9
    assert not result.paths


def test_locked_attachment_and_collision_free_paths(model):
    full = samples(model, 128)
    locked = getattr(model.backend, model.spec.module + "_locked")
    env = environment(model, [[3, 3, 3]], True)
    full = full[model.native.validate(full, env, True)]
    assert len(full) >= 10
    locked._set_fixed(full[0])
    start = full[0, :7]
    goals = full[1:10, :7]
    result = solve(model, start, goals, env, budget=.5, native=locked)
    assert_paths(model, result, start, goals, env, native=locked)
    for path in result.paths:
        expanded = np.tile(full[0], (len(path), 1)); expanded[:, :7] = path.numpy()
        assert model.native.validate(expanded, env, True).all()


def test_backend_faults_are_not_no_solution(model):
    q = samples(model)[0]
    settings = model.backend.RRTCSettings(); settings.range = 0
    with pytest.raises(ValueError, match="range"):
        solve(model, q, [q], settings=settings)
    corners = np.array([[x, y, z] for x in [3, 3.1] for y in [3, 3.1] for z in [3, 3.1]], dtype="f4")
    env = environment(model); env.add_polytope(model.backend.ConvexPolytope(corners))
    with pytest.raises(ValueError, match="polytopes"):
        solve(model, q, [q], env)


def test_self_collision_goals_remain_lane_local(model):
    rng = np.random.default_rng(1094)
    goals = rng.uniform(model.limits[:, 0], model.limits[:, 1], (41, len(model.joint_names))).astype("f4")
    env = environment(model)
    valid = model.native.validate(goals, env, True)
    assert valid.any() and (~valid).any()
    start = goals[np.flatnonzero(valid)[0]]
    result = solve(model, start, goals, env, budget=.5)
    for i in np.flatnonzero(~valid): assert result.statuses[i] == "invalid_goal"
    assert_paths(model, result, start, goals, env)


def test_extreme_finite_budget_does_not_overflow_deadline(model):
    q = samples(model)[0]
    result = solve(model, q, [q], budget=1e100)
    assert result.statuses == ["success"]


def test_minimum_tree_budget_still_attempts_direct_path(model):
    start = samples(model)[0]
    settings = model.backend.RRTCSettings()
    settings.max_samples = 2
    settings.max_iterations = 0
    result = solve(model, start, [start] * 9, settings=settings)
    assert result.statuses == ["success"] * 9
    assert result.iterations == [0] * 9
    start, goal, env = detour(model)
    result = solve(model, start, [goal] * 9, env, settings)
    assert result.statuses == ["sample_limit"] * 9
    assert not result.paths


@pytest.mark.parametrize("indices", [[], [0], [7], [0, 3, 7], list(range(9))])
def test_dynamic_arbitrary_locked_coordinates(model, indices):
    start = samples(model)[0]
    goals = np.tile(start, (9, 1))
    rng = np.random.default_rng(31)
    active = [i for i in range(len(start)) if i not in indices and i < 7]
    goals[:, active] += rng.uniform(-.002, .002, (9, len(active)))
    env = environment(model, [[3, 3, 3]], attachment=True)
    assert model.native.validate(start, env, True)
    result = solve(model, start, goals, env, locked=indices)
    assert result.statuses == ["success"] * 9
    assert_paths(model, result, start, goals, env)
    for path in result.paths:
        states = np.asarray(path.numpy())
        np.testing.assert_array_equal(states[:, indices], np.tile(start[indices], (len(states), 1)))


def test_dynamic_arm_and_finger_lock_survives_rrtc_connect(model):
    indices = [0, 7, 8]
    start, goal, env = detour(model, indices, attachment=True)
    settings = model.backend.RRTCSettings(); settings.range = .3
    result = solve(model, start, [goal] * 9, env, settings, 3., locked=indices)
    assert result.paths and any(i > 0 for i in result.iterations)
    assert_paths(model, result, start, [goal] * 9, env)
    for path in result.paths:
        states = np.asarray(path.numpy())
        np.testing.assert_array_equal(states[:, indices], np.tile(start[indices], (len(states), 1)))


@pytest.mark.parametrize("indices", [[-1], [9], [0, 0]])
def test_invalid_dynamic_locked_indices(model, indices):
    q = samples(model)[0]
    with pytest.raises(ValueError, match="locked_indices"):
        solve(model, q, [q], locked=indices)


def test_goal_must_match_locked_start_coordinates(model):
    q = samples(model)[0]
    goal = q.copy(); goal[0] += .001
    with pytest.raises(ValueError, match="locked coordinates"):
        solve(model, q, [goal], locked=[0])


def test_packed_collision_segment_does_not_reject_other_tasks(model):
    start, goal, env = detour(model)
    goals = [goal, start, start, goal, start]
    settings = model.backend.RRTCSettings(); settings.max_iterations = 0
    result = solve(model, start, goals, env, settings)
    assert result.statuses == ["iteration_limit", "success", "success", "iteration_limit", "success"]
    assert sorted(result.goal_indices) == [1, 2, 4]
    assert result.max_active_tasks == 5 and result.max_active_lanes == 8
    assert_paths(model, result, start, goals, env)


def test_connect_deadline_preempts_tiny_extension_steps(model):
    start, goal, env = detour(model)
    settings = model.backend.RRTCSettings()
    settings.range = 1e-4; settings.max_iterations = 1000000; settings.max_samples = 1000000
    before = time.monotonic()
    result = solve(model, start, [goal] * 9, env, settings, .02)
    assert time.monotonic() - before < .25
    assert result.statuses == ["timed_out"] * 9
    assert any(i > 0 for i in result.iterations)
