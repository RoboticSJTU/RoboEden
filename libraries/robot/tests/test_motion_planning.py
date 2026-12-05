"""Real published-model/native-binding regressions; build bindings before running."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from roboeden_robot import RobotRegistry, discover

ROOT = Path(__file__).resolve().parents[3]


def native_spheres(model, q):
    return np.array([[s.x, s.y, s.z, s.r] for s in model.native.fk(q)], dtype=np.float32)


def native_path_valid(model, states, env=None):
    values = model._configurations(states, 'waypoints')
    if not len(values):
        raise ValueError('empty path')
    env = model._environment(env)
    path = model.native.Path()
    for q in values:
        path.append(q)
    return model.native.validate(values[0], env, False) and path.validate(env)


def native_motion_valid(model, start, goal, env=None):
    env = model._environment(env)
    return model.native.validate(start, env, False) and model.native.validate_motion(start, goal, env, False)


def native_plan(model, start, goal, environment=None, *, lock_joints=None, settings=None):
    a, b = model.configuration(start), model.configuration(goal)
    env = model._environment(environment)
    options = model._rrtc_settings(settings)
    fixed = model._locked_joint_indices(lock_joints)
    if not np.array_equal(a[list(fixed)], b[list(fixed)]):
        raise ValueError("Locked joints must match start")
    with model._lock:
        result = model.native.rrtc_batch(a, [b.tolist()], env, options, 1.0, model.native.halton(), list(fixed))
    if result.statuses[0] == 'invalid_start':
        raise ValueError('Start configuration is in collision')
    if result.statuses[0] == 'invalid_goal':
        raise ValueError('Goal configuration is in collision')
    waypoints = np.asarray(result.paths[0].numpy()) if result.paths else np.empty((0, len(a)))
    return SimpleNamespace(waypoints=waypoints, success=len(waypoints) > 0,
                           locked_joints=tuple(model.joint_names[i] for i in fixed),
                           fixed_joints={model.joint_names[i]: float(a[i]) for i in fixed})


def raw_ik(model, poses, **kwargs):
    options = dict(retry_configs=None, num_retries=32, joint_limits=None, solver_options=None)
    options.update(kwargs)
    with model._lock:
        return model._cuda_kinematics().ik(poses, **options)


@pytest.fixture(scope="module")
def registry():
    return RobotRegistry(ROOT / "resources/robots", robot_id="libero_panda",
                         native_dir=os.environ.get('ROBOEDEN_VAMP_NATIVE_DIR'))


@pytest.fixture(scope="module")
def robot(registry):
    return registry.robot("libero_panda").motion_planning


@pytest.fixture
def q(robot):
    return robot.configuration(robot.limits.mean(axis=1))


def options(robot, iterations=400):
    settings = robot.backend.RRTCSettings()
    settings.range = 0.25
    settings.max_iterations = iterations
    settings.max_samples = iterations + 2
    return settings


def test_discovery_and_native_identity(registry):
    assert set(registry.models) == {"libero_panda/robot", "libero_panda/gripper"}
    for kind, dimension, count in [("robot", 9, 266), ("gripper", 2, 114)]:
        model = registry.robot("libero_panda", kind).motion_planning
        assert len(model.joint_names) == dimension
        assert model.native.n_spheres() == count
        assert model.native.resolution() == 32



def test_multi_robot_discovery_loads_each_owned_native_binding():
    root = ROOT/'resources/robots'
    published = discover(root)
    factory = RobotRegistry(root)
    assert set(factory.models) == set(published)
    for key, spec in published.items():
        model = factory.robot(spec.robot_id, spec.kind).motion_planning
        assert f'{model.spec.robot_id}/{model.spec.kind}' == key
        assert tuple(model.native.joint_names()) == spec.joint_names
        state = model.configuration(model.limits.mean(axis=1))
        assert len(model.native.fk(state)) == model.native.n_spheres()
        assert isinstance(model.validate(state), bool)


def test_named_joint_order_and_invalid_inputs(robot, q):
    joints = dict(reversed(list(zip(robot.joint_names, q))))
    np.testing.assert_array_equal(robot.configuration(joints), q)
    for invalid in [q[:-1], [np.nan] * len(q), {"missing": 0}, robot.limits[:, 1] + 1]:
        with pytest.raises(ValueError):
            robot.configuration(invalid)


def test_native_filter_and_uniform_expansion(registry):
    gripper = registry.robot("libero_panda", "gripper").motion_planning
    q = gripper.configuration([0.04, -0.04])
    balls = native_spheres(gripper, q)
    sphere = balls[np.argmax(balls[:, 0] + balls[:, 3])]
    extra = gripper.self_filter_extra_margin_m
    assert extra == .0125
    surface = sphere[:3] + [sphere[3] + extra + 0.001, 0, 0]
    points = np.asarray([balls[0, :3], surface, [5, 5, 5]], dtype=np.float32)
    zero = gripper.filter_self_from_pointcloud(points, q, point_radius=0)
    padded = gripper.filter_self_from_pointcloud(points, q, point_radius=0.002)
    assert len(zero) == 2 and len(padded) == 1
    np.testing.assert_array_equal(padded, [[5, 5, 5]])
    native = gripper.native.filter_self_from_pointcloud(points.tolist(), 0.002 + extra, q, gripper._make_environment())
    np.testing.assert_array_equal(padded, native)


@pytest.mark.parametrize('kind', ['robot', 'gripper'])
@pytest.mark.parametrize('geometry', ['sphere', 'pointcloud', 'cuboid'])
def test_native_filter_environment_union_and_boundary(registry, kind, geometry):
    """Body and environment rejection compose without changing boundary semantics."""
    model = registry.robot('libero_panda', kind).motion_planning
    q = model.configuration(model.limits.mean(axis=1))
    env = model.backend.Environment()
    center = [4., 0., 0.]
    if geometry == 'sphere':
        env.add_sphere(model.backend.Sphere(center, .125))
    elif geometry == 'pointcloud':
        env.add_pointcloud([center], .0625, .0625, .125)
    else:
        env.add_cuboid(model.backend.Cuboid(center, [0., 0., 0.], [.125]*3))
    # Exactly representable radii/coordinates: primitive tangency is retained,
    # whereas CAPT uses an inclusive distance comparison and removes tangency.
    tangent = np.float32(4.1875)
    inside = np.nextafter(tangent, np.float32(4.))
    outside = np.nextafter(tangent, np.float32(5.))
    far = [6., 0., 0.]
    points = np.asarray([far, center, [inside, 0, 0], [tangent, 0, 0],
                         [outside, 0, 0], far, native_spheres(model, q)[0, :3]], dtype=np.float32)
    expected = points[[0, 4, 5] if geometry == 'pointcloud' else [0, 3, 4, 5]]
    # One batch covers repeated rows and a SIMD tail; small inputs are checked below.
    points = np.tile(points, (43, 1))
    expected = np.tile(expected, (43, 1))
    original = points.copy()
    result = model.native.filter_self_from_pointcloud(points.tolist(), .0625, q, env)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(points, original)
    assert model.native.filter_self_from_pointcloud([], .0625, q, env) == []
    assert model.native.filter_self_from_pointcloud([center, center], .0625, q, env) == []
    np.testing.assert_array_equal(
        model.native.filter_self_from_pointcloud([far, far], .0625, q, env), [far, far])


@pytest.mark.parametrize('kind', ['robot', 'gripper'])
@pytest.mark.parametrize('radius', [0., .0145])
def test_native_filter_capt_batch_matches_exact_point_queries(registry, kind, radius):
    """Spatial/SIMD rejection must agree with exhaustive single-point filtering."""
    model = registry.robot('libero_panda', kind).motion_planning
    rng = np.random.default_rng(419)
    for pose in range(3):
        q = model.configuration(rng.uniform(model.limits[:, 0], model.limits[:, 1]))
        env = model.backend.Environment()
        payload = np.column_stack([rng.uniform(-1, 1, (41, 3)), rng.uniform(0, .2, 41)]).astype(np.float32)
        for s in payload:
            env.add_sphere(model.backend.Sphere(s[:3].tolist(), float(s[3])))
        balls = np.concatenate([native_spheres(model, q), payload])
        surface = balls[:, :3].copy()
        surface[:, 0] += balls[:, 3] + np.float32(radius)
        inside, outside = surface.copy(), surface.copy()
        inside[:, 0] = np.nextafter(surface[:, 0], -np.inf)
        outside[:, 0] = np.nextafter(surface[:, 0], np.inf)
        points = np.concatenate([rng.uniform(-2, 2, (257+pose, 3)), balls[:, :3],
                                 surface, inside, outside, surface[:11]]).astype(np.float32)
        expected = [kept for p in points for kept in
                    model.native.filter_self_from_pointcloud([p.tolist()], radius, q, env)]
        actual = model.native.filter_self_from_pointcloud(points.tolist(), radius, q, env)
        np.testing.assert_array_equal(actual, expected)


def test_native_filter_capt_fallback_preserves_extreme_inputs(robot, q):
    env = robot.backend.Environment()
    env.add_sphere(robot.backend.Sphere([4., 0., 0.], .125))
    for exceptional in ([1.e7, 0, 0], [np.nan, 0, 0], [np.inf, 0, 0]):
        points = [[6., 0., 0.], [4., 0., 0.]] * 130 + [exceptional]
        expected = [p for point in points for p in
                    robot.native.filter_self_from_pointcloud([point], .01, q, env)]
        np.testing.assert_array_equal(
            robot.native.filter_self_from_pointcloud(points, .01, q, env), expected)


@pytest.mark.parametrize('kind', ['robot', 'gripper'])
def test_filter_attachment_pose_expansion_and_input_preservation(registry, kind):
    model = registry.robot('libero_panda', kind).motion_planning
    q = model.configuration(model.limits.mean(axis=1))
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    transform[:3, 3] = [.2, .1, .8]
    balls = np.array([[.1, 0, 0, .02], [0, .2, 0, .03]], dtype=np.float32)
    payload = {'spheres': balls, 'T_eef_object': transform}
    # Independent matrix composition checks native attachment frame conventions.
    posed = np.asarray(model.native.eefk(q)) @ transform
    centers = balls[:, :3] @ posed[:3, :3].T + posed[:3, 3]
    near = centers[0] + [balls[0, 3] + model.self_filter_extra_margin_m + .001, 0, 0]
    points = np.vstack([centers, near, [5, 5, 5], [4, 4, 4], [5, 5, 5],
                        native_spheres(model, q)[0, :3]]).astype(np.float32)
    points.setflags(write=False)
    balls.setflags(write=False)
    transform.setflags(write=False)
    original = points.copy()
    original_balls, original_transform = balls.copy(), transform.copy()
    unpadded = model.filter_self_from_pointcloud(points, q, attachment=payload, point_radius=0)
    padded = model.filter_self_from_pointcloud(points, q, attachment=payload)
    np.testing.assert_allclose(unpadded, np.vstack([near, points[3:6]]), atol=1e-7)
    np.testing.assert_array_equal(padded, points[3:6])
    assert padded.dtype == np.float32
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(payload['spheres'], original_balls)
    np.testing.assert_array_equal(payload['T_eef_object'], original_transform)
    assert model.filter_self_from_pointcloud(centers, q, attachment=payload).shape == (0, 3)
    assert model.filter_self_from_pointcloud(np.empty((0, 3)), q, attachment=payload).shape == (0, 3)
    if kind == 'robot':
        moved = q.copy()
        moved[0] += 1
        retained = model.filter_self_from_pointcloud(centers, moved, attachment=payload)
        np.testing.assert_array_equal(retained, centers.astype(np.float32))


@pytest.mark.parametrize('payload', [
    {}, {'spheres': [[0, 0, 0, .01]]},
    {'spheres': np.empty((0, 4)), 'T_eef_object': np.eye(4)},
    {'spheres': [[0, 0, 0, -.01]], 'T_eef_object': np.eye(4)},
    {'spheres': [[np.nan, 0, 0, .01]], 'T_eef_object': np.eye(4)},
    {'spheres': [[0, 0, 0, .01]], 'T_eef_object': np.zeros((4, 4))},
])
def test_filter_rejects_invalid_attachment_even_with_empty_cloud(robot, q, payload):
    with pytest.raises(ValueError):
        robot.filter_self_from_pointcloud(np.empty((0, 3)), q, attachment=payload)


def test_pointcloud_and_primitive_collision(robot, q):
    center = native_spheres(robot, q)[50, :3]
    assert not robot._validate(q, robot._make_environment(spheres=[[*center, 0.001]]))
    assert not robot._validate(q, robot._make_environment(pointcloud=[center]))
    assert robot._validate(q, robot._make_environment(pointcloud=[[5, 5, 5]]))


def test_native_attachment_and_filter_semantics(robot, q):
    transform = np.eye(4, dtype=np.float32)
    transform[2, 3] = 0.4
    payload = {'spheres': [[0, 0, 0, 0.015]], 'T_eef_object': transform}
    center = (np.asarray(robot.native.eefk(q)) @ transform)[:3, 3]
    attached = robot._make_environment(attachment=payload)
    assert robot._validate(q, attached)
    obstacle = [[*center, 0.001]]
    assert robot._validate(q, robot._make_environment(spheres=obstacle))
    blocked = robot._make_environment(spheres=obstacle, attachment=payload)
    assert not robot._validate(q, blocked)
    assert len(robot.filter_self_from_pointcloud([center], q)) == 1
    assert robot.filter_self_from_pointcloud([center], q, attachment=payload).shape == (0, 3)
    rmin, rmax = robot.native.min_max_radii()
    with pytest.raises(ValueError, match="query_radius_range"):
        robot._make_environment(pointcloud=[center], attachment=payload)
    cloud = robot._make_environment(pointcloud=[center], attachment=payload, query_radius_range=(min(rmin, 0.015), max(rmax, 0.015)))
    assert not robot._validate(q, cloud)
    goal = q.copy()
    goal[0] += .1
    assert native_plan(robot, q, goal, attached, lock_joints=robot.joint_names[-2:], settings=options(robot)).success
    with pytest.raises(ValueError, match="Start configuration"):
        native_plan(robot, q, goal, blocked, lock_joints=robot.joint_names[-2:], settings=options(robot))


def test_rrtc_native_parity_unlocked(robot, q):
    goal = q.copy()
    goal[0] += .1
    goal[-2:] = [.03, -.03]
    env, settings = robot._make_environment(), options(robot)
    native = robot.native.rrtc(q, goal, env, settings, robot.native.halton())
    result = native_plan(robot, q, goal, env, lock_joints=None, settings=settings)
    assert result.success and result.fixed_joints == {}
    np.testing.assert_array_equal(result.waypoints, native.path.numpy())
    np.testing.assert_array_equal(result.waypoints[0], q)
    np.testing.assert_array_equal(result.waypoints[-1], goal)
    assert native_path_valid(robot, result.waypoints, env)


def barrier_problem(robot, q):
    a, b = q.copy(), q.copy()
    a[0], b[0] = -.65, .65
    mid = native_spheres(robot, q)
    ends = np.concatenate([native_spheres(robot, a), native_spheres(robot, b)])
    distances = np.linalg.norm(mid[:, None, :3] - ends[None, :, :3], axis=-1) - ends[None, :, 3]
    index = np.argmax(distances.min(axis=1))
    assert distances[index].min() > .005
    env = robot._make_environment(spheres=[[*mid[index, :3], 0.001]])
    assert robot._validate(a, env) and robot._validate(b, env)
    assert not native_path_valid(robot, [a, b], env)
    return a, b, env


def test_locked_gripper_detour_and_empty_result(robot, q):
    a, b, env = barrier_problem(robot, q)
    failed = native_plan(robot, a, b, env, lock_joints=robot.joint_names[-2:], settings=options(robot, iterations=0))
    assert not failed.success and failed.waypoints.shape == (0, 9)
    result = native_plan(robot, a, b, env, lock_joints=robot.joint_names[-2:], settings=options(robot, iterations=2000))
    assert result.success and len(result.waypoints) > 2
    np.testing.assert_array_equal(result.waypoints[:, -2:], np.tile(a[-2:], (len(result.waypoints), 1)))
    assert native_path_valid(robot, result.waypoints, env)
    for first, second in zip(result.waypoints[:-1], result.waypoints[1:]):
        for sample in np.linspace(first, second, 50):
            assert robot._validate(sample, env)


def test_locked_goal_mismatch_and_gripper_only(registry, robot, q):
    goal = q.copy()
    goal[-1] += .01
    with pytest.raises(ValueError, match="Locked joints"):
        native_plan(robot, q, goal, lock_joints=robot.joint_names[-2:])
    gripper = registry.robot("libero_panda", "gripper").motion_planning
    with pytest.raises(ValueError, match="Locked joints"):
        native_plan(gripper, [0.02, -0.02], [0.03, -0.03], lock_joints=robot.joint_names[-2:])
    assert native_plan(gripper, [0.02, -0.02], [0.03, -0.03]).success


def test_concurrent_locked_states_do_not_leak(robot, q):
    def run(opening):
        a = q.copy()
        a[-2:] = [opening, -opening]
        b = a.copy()
        b[0] += .15
        result = native_plan(robot, a, b, lock_joints=robot.joint_names[-2:], settings=options(robot))
        assert result.success
        np.testing.assert_array_equal(result.waypoints[:, -2:], np.tile(a[-2:], (len(result.waypoints), 1)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, [.01, .02, .03, .04] * 2))


def test_path_edge_cases_and_input_guards(robot, q):
    with pytest.raises(ValueError, match="empty"):
        native_path_valid(robot, np.empty((0, 9)))
    assert native_path_valid(robot, [q])
    blocked = robot._make_environment(spheres=[[*native_spheres(robot, q)[0, :3], 0.001]])
    assert not native_path_valid(robot, [q], blocked)
    assert not native_motion_valid(robot, q, q, blocked)
    assert native_motion_valid(robot, q, q)
    with pytest.raises(ValueError):
        robot.validate(q, attachment={'spheres': [[0, 0, 0, -0.1]], 'T_eef_object': np.eye(4)})
    with pytest.raises(ValueError):
        robot.validate(q, attachment={'spheres': [[0, 0, 0, 0.1]], 'T_eef_object': np.zeros((4, 4))})
    with pytest.raises(ValueError):
        robot.validate(q, pointcloud=[[np.nan, 0, 0]])
    with pytest.raises(ValueError):
        robot.validate(q, point_radius=-1)


def copy_publication(root):
    directory = root / "libero_panda"
    directory.mkdir(parents=True)
    original = ROOT / "resources/robots/libero_panda"
    for filename in ["robot_config.json", *[f"{kind}{suffix}" for kind in ("robot", "gripper")
                                           for suffix in ("_vamp.json", "_vamp.hh", "_spheres.json", "_spheres.urdf")],
                     "robot.urdf", "gripper_source.urdf", "cameras.json"]:
        shutil.copy2(original / filename, directory / filename)
    shutil.copytree(original/'graspgenx', directory/'graspgenx')
    return directory


def test_relocation_stale_and_tampered_models(registry, tmp_path):
    configs = tmp_path / "relocated/robot_configs"
    directory = copy_publication(configs)
    moved = RobotRegistry(configs, native_dir=registry.native_dir)
    assert moved.robot("libero_panda").motion_planning.spec.header.parent == directory
    profile_path = directory / "robot_config.json"
    profile = json.loads(profile_path.read_text())
    profile["description"] = "changed publication"
    profile_path.write_text(json.dumps(profile))
    RobotRegistry(configs, native_dir=registry.native_dir)  # unrelated metadata needs no recompile
    profile['controllable_joint_order'].reverse()
    profile_path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="partition is stale"):
        RobotRegistry(configs, native_dir=registry.native_dir).robot('libero_panda').motion_planning
    manifest_path = directory / "robot_vamp.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["header_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash mismatch"):
        discover(configs)


def test_installed_vamp_can_coexist(registry):
    vamp = pytest.importorskip("vamp", reason="Optional upstream VAMP coexistence check")
    assert registry.backend.Environment is not vamp.Environment
    assert isinstance(registry.backend.Environment(), registry.backend.Environment)


def test_published_binding_receipt_loads_and_rejects_tampering(registry, tmp_path):
    configs = tmp_path / 'resources/robots'
    directory = copy_publication(configs)
    profile_path = directory / 'robot_config.json'
    # Load from the published pointer, without an explicit native_dir/cache search.
    source = registry.native_dir
    destination = directory / 'vamp_python' / source.name
    from robot_spheres_mcp.python_bindings import refresh
    refresh(directory, native_dir=source)
    profile = json.loads(profile_path.read_text())
    assert RobotRegistry(configs).robot('libero_panda').motion_planning.native.dimension() == 9
    profile['python_bindings']['build_manifest_sha256'] = '0' * 64
    profile_path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match='manifest hash mismatch'):
        RobotRegistry(configs)
    # Replace, rather than truncate, a binary which may already be memory mapped.
    metadata = json.loads((destination / 'build.json').read_text())
    binary = destination / metadata['extension']
    binary.unlink()
    binary.write_bytes(b'invalid extension')
    with pytest.raises(ValueError, match='binary is corrupted'):
        refresh(directory, native_dir=source)
    shutil.rmtree(destination)
    with pytest.raises(FileNotFoundError):
        RobotRegistry(configs)  # Runtime never starts a build to repair missing binaries.


def test_import_does_not_initialize_torch_or_mcp():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-c",
        "import roboeden_robot.motion_planning,sys; assert not {'torch','mcp','basic_manipulation_mcp','robot_spheres_mcp'} & sys.modules.keys()"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('kind', ['robot', 'gripper'])
def test_batch_fk_matches_single_state_and_independent_eef_fk(registry, kind):
    from robot_spheres_mcp.model import Model
    model = registry.robot('libero_panda', kind).motion_planning
    source = 'robot.urdf' if kind == 'robot' else 'gripper_source.urdf'
    urdf = Model(ROOT / 'resources/robots/libero_panda' / source)
    rng = np.random.default_rng(1047)
    full = rng.uniform(model.limits[:, 0], model.limits[:, 1], size=(8, len(model.joint_names)))
    states = full[::2]  # Non-contiguous batches must preserve row order.
    spheres, poses = model.fk(states), model.eefk(states)
    assert spheres.shape == (4, model.native.n_spheres(), 4)
    assert poses.shape == (4, 4, 4)
    assert spheres.dtype == poses.dtype == np.float32
    for i, q in enumerate(states):
        np.testing.assert_allclose(spheres[i], native_spheres(model, q), atol=3e-06, rtol=0)
        np.testing.assert_allclose(poses[i], np.asarray(model.native.eefk(q)), atol=3e-06, rtol=0)
        expected = urdf.fk(dict(zip(model.joint_names, q)))[model.spec.end_effector]
        np.testing.assert_allclose(poses[i], expected, atol=2e-6)
    assert model.fk(np.empty((0, len(model.joint_names)))).shape == (0, model.native.n_spheres(), 4)
    assert model.eefk(np.empty((0, len(model.joint_names)))).shape == (0, 4, 4)
    np.testing.assert_array_equal(model.eefk(states[:1].tolist()), poses[:1])


@pytest.mark.parametrize('method', ['fk', 'eefk', '_validate_trajectory'])
def test_batch_and_trajectory_input_validation(robot, q, method):
    function = getattr(robot, method)
    for value in [q, [q[:-1]], np.zeros((1, 1, len(q))), [[np.nan] * len(q)], [[np.inf] * len(q)]]:
        with pytest.raises(ValueError):
            function(value)
    high = np.maximum(robot.limits[:, 1], np.asarray(robot.native.upper_bounds(), dtype=np.float64))
    invalid = q.astype(np.float64)
    invalid[0] = np.nextafter(high[0], np.inf)  # Must reject before float32 rounding erases excess.
    with pytest.raises(ValueError, match=r'\[1\].*outside published limits'):
        function([q, invalid])


def test_trajectory_reports_interior_collision_and_checks_remaining_segments(robot, q):
    from roboeden_robot.motion_planning.api import _TrajectoryValidationResult
    a, b, env = barrier_problem(robot, q)
    states = [a, a, b, b]
    report = robot._validate_trajectory(states, env)
    assert isinstance(report, _TrajectoryValidationResult)
    assert report.joint_names == robot.joint_names and report.resolution == robot.native.resolution()
    np.testing.assert_array_equal(report.waypoint_valid, [True] * 4)
    np.testing.assert_array_equal(report.segment_valid, [True, False, True])
    assert not report.valid and report.first_invalid_waypoint is None
    assert report.first_invalid_segment == 1
    assert report.valid == native_path_valid(robot, states, env)
    with pytest.raises(ValueError):
        report.segment_valid[0] = False
    result = native_plan(robot, a, b, env, lock_joints=robot.joint_names[-2:], settings=options(robot, iterations=2000))
    assert result.success and robot._validate_trajectory(result.waypoints, env).valid


def test_trajectory_bad_endpoints_single_state_and_empty(robot, q):
    a, b, env = barrier_problem(robot, q)
    assert not robot._validate(q, env)
    report = robot._validate_trajectory([a, q, b, b], env)
    np.testing.assert_array_equal(report.waypoint_valid, [True, False, True, True])
    np.testing.assert_array_equal(report.segment_valid, [False, False, True])
    assert report.first_invalid_waypoint == 1 and report.first_invalid_segment == 0
    for states in [[q, a], [a, q], [q, q]]:
        assert not robot._validate_trajectory(states, env).valid
    good = robot._validate_trajectory([a], env)
    assert good.valid and good.segment_valid.shape == (0,)
    assert good.first_invalid_waypoint is good.first_invalid_segment is None
    bad = robot._validate_trajectory([q], env)
    assert not bad.valid and bad.first_invalid_waypoint == 0 and bad.first_invalid_segment is None
    with pytest.raises(ValueError, match='empty trajectory'):
        robot._validate_trajectory(np.empty((0, len(q))), env)


def test_trajectory_attachment_and_gripper_models(registry, robot, q):
    transform = np.eye(4)
    transform[2, 3] = .4
    payload = {'spheres': [[0, 0, 0, 0.015]], 'T_eef_object': transform}
    center = (np.asarray(robot.native.eefk(q)) @ transform)[:3, 3]
    obstacle = [[*center, .001]]
    assert robot._validate_trajectory([q, q], robot._make_environment(spheres=obstacle)).valid
    report = robot._validate_trajectory([q, q], robot._make_environment(spheres=obstacle, attachment=payload))
    np.testing.assert_array_equal(report.waypoint_valid, [False, False])
    np.testing.assert_array_equal(report.segment_valid, [False])
    gripper = registry.robot('libero_panda', 'gripper').motion_planning
    states = [[.02, -.02], [.03, -.03]]
    assert gripper._validate_trajectory(states).valid == native_path_valid(gripper, states)
    assert gripper._validate_trajectory(states).valid


@pytest.mark.parametrize('polytope', [False, True])
def test_trajectory_waypoint_dispatch_preserves_geometry_support(robot, q, monkeypatch, polytope):
    a, b, env = barrier_problem(robot, q)
    states = np.stack([a, q, b, b])
    if polytope:
        corners = np.array([[x, y, z] for x in [3, 3.1] for y in [3, 3.1]
                            for z in [3, 3.1]], dtype=np.float32)
        env.add_polytope(robot.backend.ConvexPolytope(corners))
    # Also exercise new dispatch against historical bindings that lack metadata.
    query = getattr(robot.backend, '_has_polytopes', None)
    if query is not None:
        assert query(env) is polytope
    else:
        monkeypatch.setattr(robot.backend, '_has_polytopes', lambda scene: polytope, raising=False)
    validate = robot.native.validate
    expected = [validate(row, env, False) for row in states]
    calls = []

    def record(values, scene, check_bounds):
        calls.append(np.asarray(values).shape)
        return validate(values, scene, check_bounds)

    monkeypatch.setattr(robot.native, 'validate', record)
    report = robot._validate_trajectory(states, env)
    np.testing.assert_array_equal(report.waypoint_valid, expected)
    np.testing.assert_array_equal(report.segment_valid, [False, False, True])
    assert calls == ([q.shape] * len(states) if polytope else [])


def test_trajectory_previous_binding_keeps_scalar_support(robot, q, monkeypatch):
    monkeypatch.delattr(robot.backend, '_has_polytopes', raising=False)
    assert robot._validate_trajectory([q, q]).valid


@pytest.mark.parametrize('locked', [False, True])
def test_pipeline_densifies_preserves_endpoints_and_never_filters(robot, q, monkeypatch, locked):
    def forbidden(*args, **kwargs):
        raise AssertionError('Pipeline must not filter point clouds')
    monkeypatch.setattr(robot, 'filter_self_from_pointcloud', forbidden)
    monkeypatch.setattr(robot.native, 'filter_self_from_pointcloud', forbidden)
    goal = q.copy()
    goal[0] += .5
    if not locked:
        goal[-2:] = [.03, -.03]
    points = np.array([[5., 5., 5.]], dtype=np.float32)
    result = robot.plan_trajectory(q, [goal], time_limit=1.0, filtered_pointcloud=points, lock_joints=robot.joint_names[-2:] if locked else None,
                                   settings=options(robot))
    assert result.success[0] and len(result.trajectories[0]) > 2
    np.testing.assert_array_equal(result.trajectories[0][0], q)
    np.testing.assert_array_equal(result.trajectories[0][-1], goal)
    np.testing.assert_array_equal(points, [[5., 5., 5.]])
    assert robot._validate_trajectory(result.trajectories[0], robot._make_environment(pointcloud=points)).valid
    assert result.locked_joints == (robot.joint_names[-2:] if locked else ())
    if locked:
        np.testing.assert_array_equal(result.trajectories[0][:, -2:], np.tile(q[-2:], (len(result.trajectories[0]), 1)))


def test_pipeline_real_cloud_detour_and_no_path(robot, q, monkeypatch):
    a, b = q.copy(), q.copy()
    a[0], b[0] = -.65, .65
    mid = native_spheres(robot, q)
    ends = np.concatenate([native_spheres(robot, a), native_spheres(robot, b)])
    clearance = np.linalg.norm(mid[:, None, :3] - ends[None, :, :3], axis=-1) - ends[None, :, 3]
    points = mid[[np.argmax(clearance.min(axis=1))], :3]
    env = robot._make_environment(pointcloud=points, point_radius=0.001)
    assert robot._validate(a, env) and robot._validate(b, env)
    assert not native_path_valid(robot, [a, b], env)
    result = robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=points, point_radius=.001,
                                   lock_joints=robot.joint_names[-2:], settings=options(robot, iterations=2000))
    assert result.success[0] and len(result.trajectories[0]) > 2
    assert robot._validate_trajectory(result.trajectories[0], env).valid
    for first, second in zip(result.trajectories[0][:-1], result.trajectories[0][1:]):
        for sample in np.linspace(first, second, 20):
            assert robot._validate(sample, env)
    native_locked = robot.native
    def forbidden(*args, **kwargs):
        raise AssertionError('No-path result must not enter simplification')
    monkeypatch.setattr(native_locked, 'simplify', forbidden)
    failed = robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=points, point_radius=.001,
                                   lock_joints=robot.joint_names[-2:], settings=options(robot, iterations=0))
    assert not failed.success.any() and not failed.trajectories


def test_pipeline_rejects_endpoint_collisions_before_search(robot, q, monkeypatch):
    a = q.copy()
    a[0] = -.65
    balls, start_balls = native_spheres(robot, q), native_spheres(robot, a)
    clearance = np.linalg.norm(balls[:, None, :3] - start_balls[None, :, :3], axis=-1) - start_balls[None, :, 3]
    points = balls[[np.argmax(clearance.min(axis=1))], :3]
    assert robot._validate(a, robot._make_environment(pointcloud=points))
    def forbidden(*args, **kwargs):
        raise AssertionError('Colliding endpoint must not enter RRTC')
    monkeypatch.setattr(robot.native, 'rrtc', forbidden)
    start_blocked = robot.plan_trajectory(q, [a], time_limit=1.0, filtered_pointcloud=points)
    goal_blocked = robot.plan_trajectory(a, [q], time_limit=1.0, filtered_pointcloud=points)
    assert start_blocked.statuses == ('invalid_start',) and not start_blocked.iterations.any()
    assert goal_blocked.statuses == ('invalid_goal',) and not goal_blocked.iterations.any()
    # A robot observation supplied in error is never silently filtered away.
    raw = robot.plan_trajectory(q, [q], time_limit=1.0,
                                      filtered_pointcloud=native_spheres(robot, q)[:1, :3])
    assert raw.statuses == ('invalid_start',)


def test_pipeline_uses_attachment_for_collision_checks(robot, q):
    transform = np.eye(4)
    transform[2, 3] = .4
    payload = {'spheres': [[0, 0, 0, 0.015]], 'T_eef_object': transform}
    rmin, rmax = robot.native.min_max_radii()
    radii = (min(rmin, .015), max(rmax, .015))
    goal = q.copy()
    goal[0] += .1
    result = robot.plan_trajectory(q, [goal], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)),
                                   attachment=payload, query_radius_range=radii, lock_joints=robot.joint_names[-2:])
    assert result.success[0]
    assert robot._validate_trajectory(result.trajectories[0], robot._make_environment(attachment=payload)).valid
    center = (np.asarray(robot.native.eefk(q)) @ transform)[:3, 3]
    assert robot.plan_trajectory(q, [goal], time_limit=1.0, filtered_pointcloud=[center]).success
    blocked = robot.plan_trajectory(q, [goal], time_limit=1.0, filtered_pointcloud=[center],
                                          attachment=payload, query_radius_range=radii)
    assert blocked.statuses == ('invalid_start',)
    with pytest.raises(ValueError, match='query_radius_range'):
        robot.plan_trajectory(q, [goal], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)), attachment=payload)
    # The payload also participates between endpoints and during postprocessing.
    a, b = q.copy(), q.copy()
    a[0], b[0] = -.65, .65
    env = robot._make_environment(pointcloud=[center], point_radius=0.001, attachment=payload, query_radius_range=radii)
    assert robot._validate(a, env) and robot._validate(b, env)
    assert not native_path_valid(robot, [a, b], env)
    detour = robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=[center], point_radius=.001,
                                   attachment=payload, query_radius_range=radii,
                                   lock_joints=robot.joint_names[-2:], settings=options(robot, iterations=2000))
    assert detour.success[0] and robot._validate_trajectory(detour.trajectories[0], env).valid


def test_pipeline_does_not_return_unvalidated_trajectory(robot, q, monkeypatch):
    from dataclasses import replace
    original = robot._validate_trajectories
    def invalid(*args, **kwargs):
        reports = original(*args, **kwargs)
        return [replace(report, waypoint_valid=np.zeros_like(report.waypoint_valid)) for report in reports]
    monkeypatch.setattr(robot, '_validate_trajectories', invalid)
    goal = q.copy()
    goal[0] += .1
    result = robot.plan_trajectory(q, [goal], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)))
    assert not result.trajectories and result.statuses == ('postprocessing_failed',)


def test_pipeline_config_reload_and_gripper_only(registry, tmp_path):
    robot = registry.robot('libero_panda', 'gripper').motion_planning
    config = tmp_path / 'packages.toml'
    config.write_text('schema_version = 1\n[pointcloud]\nvoxel_radius_m = 0.005\n[motion_planning]\npoint_radius_m = 0.002\n[motion_planning.interpolation]\nresolution = 32\n')
    a, b = [.01, -.01], [.04, -.04]
    coarse = robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)), config_path=config)
    config.write_text('schema_version = 1\n[pointcloud]\nvoxel_radius_m = 0.005\n[motion_planning]\npoint_radius_m = 0.002\n[motion_planning.interpolation]\nresolution = 256\n')
    fine = robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)), config_path=config)
    assert coarse.success[0] and fine.success[0] and len(fine.trajectories[0]) > len(coarse.trajectories[0])
    assert robot._validate_trajectory(fine.trajectories[0]).valid
    with pytest.raises(ValueError, match='Locked joints'):
        robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)), lock_joints=robot.joint_names[-2:])
    for invalid_cloud in [None, [], [[np.nan, 0, 0]], [[0, 0]]]:
        with pytest.raises(ValueError):
            robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=invalid_cloud)


@pytest.mark.parametrize('config_text', [
    'schema_version = 2',
    'schema_version = true',
    'schema_version = 1',
    'schema_version = 1\n[motion_planning.interpolation]\nresolution = 0',
    'schema_version = 1\n[motion_planning.interpolation]\nresolution = -1',
    'schema_version = 1\n[motion_planning.interpolation]\nresolution = 32.0',
    'schema_version = 1\n[motion_planning.interpolation]\nresolution = true',
])
def test_pipeline_rejects_invalid_config(robot, q, tmp_path, config_text):
    config = tmp_path / 'packages.toml'
    config.write_text(config_text)
    with pytest.raises(ValueError):
        robot.plan_trajectory(q, [q], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)), config_path=config)


def test_pipeline_locked_concurrency(robot, q):
    def run(opening):
        a = q.copy()
        a[-2:] = [opening, -opening]
        b = a.copy()
        b[0] += .4
        result = robot.plan_trajectory(a, [b], time_limit=1.0, filtered_pointcloud=np.empty((0, 3)), lock_joints=robot.joint_names[-2:])
        assert result.success[0]
        np.testing.assert_array_equal(result.trajectories[0][:, -2:], np.tile(a[-2:], (len(result.trajectories[0]), 1)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, [.01, .04] * 2))


def test_cuda_batch_fk_uses_tensor_backend_without_repeated_native_fk(registry, monkeypatch):
    import torch
    model = registry.robot('libero_panda').motion_planning
    rng = np.random.default_rng(16)
    states = rng.uniform(model.limits[:, 0], model.limits[:, 1], (32, len(model.joint_names)))
    expected = np.stack([native_spheres(model, q) for q in states])
    expected_eef = np.stack([np.asarray(model.native.eefk(q)) for q in states])
    model.fk(states[:1])  # Resolve sphere permutation once.
    assert model._gpu.chain.device == torch.device('cuda:0')
    assert model._gpu.balls.is_cuda
    def forbidden(*args):
        raise AssertionError('Batch computation must not call per-state VAMP FK')
    monkeypatch.setattr(model.native, 'fk', forbidden)
    monkeypatch.setattr(model.native, 'eefk', forbidden)
    np.testing.assert_allclose(model.fk(states), expected, atol=3e-6, rtol=0)
    np.testing.assert_allclose(model.eefk(states), expected_eef, atol=3e-6, rtol=0)


def test_cuda_ik_native_batch_and_independent_vamp_fk(registry, monkeypatch):
    import pytorch_kinematics as pk
    from roboeden_robot.motion_planning import IKResult
    model = registry.robot('libero_panda').motion_planning
    q = model.configuration(model.limits.mean(axis=1))
    other = q.copy(); other[0] += .2; other[2] -= .15
    targets = np.stack([np.asarray(model.native.eefk(q)), np.asarray(model.native.eefk(other))])
    indices = [model.joint_names.index(n) for n in model.ik_joint_names]
    assert len(indices) == 7
    seeds = np.stack([q[indices] + .01, other[indices] - .01])
    original = pk.PseudoInverseIK.solve
    def checked(solver, goals):
        assert solver.chain.device.type == 'cuda'
        assert solver.initial_config.is_cuda and goals.get_matrix().is_cuda
        result = original(solver, goals)
        assert result.solutions.is_cuda and result.converged.is_cuda
        return result
    monkeypatch.setattr(pk.PseudoInverseIK, 'solve', checked)
    result = raw_ik(model, targets, retry_configs=seeds, solver_options={'pos_tolerance': 0.0001, 'rot_tolerance': 0.001, 'max_iterations': 100})
    assert isinstance(result, IKResult) and result.device == 'cuda:0'
    assert result.solutions.shape == (2, 2, 7)
    assert result.converged.shape == result.err_pos.shape == result.err_rot.shape == (2, 2)
    assert result.converged.any(axis=1).all()
    assert result.solutions.dtype == np.float32 and result.converged.dtype == bool
    for target_idx, seed_idx in np.argwhere(result.converged):
        state = q.copy(); state[indices] = result.solutions[target_idx, seed_idx]
        actual = np.asarray(model.native.eefk(state))
        assert np.linalg.norm(actual[:3, 3] - targets[target_idx, :3, 3]) < 1.1e-4
        from scipy.spatial.transform import Rotation
        assert Rotation.from_matrix(actual[:3, :3] @ targets[target_idx, :3, :3].T).magnitude() < 1.1e-3


def test_cuda_ik_native_sampling_failure_and_empty(registry):
    import torch
    model = registry.robot('libero_panda').motion_planning
    q = model.configuration(model.limits.mean(axis=1))
    torch.manual_seed(2026)
    result = raw_ik(model, [np.asarray(model.native.eefk(q))], num_retries=16, solver_options={'max_iterations': 100})
    assert result.solutions.shape == (1, 16, 7) and result.converged.any()
    far = np.eye(4); far[:3, 3] = 100
    failed = raw_ik(model, [far], num_retries=2, solver_options={'max_iterations': 3})
    assert failed.solutions.shape == (1, 2, 7) and not failed.converged.any()
    assert np.isfinite(failed.solutions).all()
    empty = raw_ik(model, np.empty((0, 4, 4)), num_retries=3)
    assert empty.solutions.shape == (0, 3, 7) and empty.converged.shape == (0, 3)
    assert empty.iterations == 0


def test_cuda_ik_limits_restored_between_calls(registry):
    model = registry.robot('libero_panda').motion_planning
    q = model.configuration(model.limits.mean(axis=1))
    indices = [model.joint_names.index(n) for n in model.ik_joint_names]
    seed = q[indices].astype(float)
    limits = np.column_stack([seed - .1, seed + .1])
    limits[0] = seed[0]  # Fixed joint via equal native bounds.
    low = model._gpu.serial.low.clone()
    result = raw_ik(model, [np.asarray(model.native.eefk(q))], retry_configs=[seed], joint_limits=limits, solver_options={'clamp_to_limits': True})
    assert result.converged.all()
    np.testing.assert_allclose(result.solutions[0, 0], seed, atol=1e-5)
    np.testing.assert_array_equal(model._gpu.serial.low.cpu(), low.cpu())
    with pytest.raises(AttributeError):
        raw_ik(model, [np.asarray(model.native.eefk(q))], joint_limits=limits, solver_options={'line_search': object()})
    np.testing.assert_array_equal(model._gpu.serial.low.cpu(), low.cpu())


@pytest.mark.parametrize('kwargs', [
    {'num_retries': 0}, {'retry_configs': np.zeros((2, 9))},
    {'retry_configs': np.full((1, 7), np.nan)}, {'joint_limits': np.zeros((9, 2))},
    {'joint_limits': np.tile([-100, 100], (7, 1))},
    {'solver_options': {'constraints': {}}}, {'solver_options': {'max_iterations': 0}},
    {'solver_options': {'pos_tolerance': np.nan}},
])
def test_cuda_ik_rejects_invalid_options(robot, q, kwargs):
    with pytest.raises(ValueError):
        raw_ik(robot, [np.asarray(robot.native.eefk(q))], **kwargs)


def test_cuda_ik_rejects_invalid_poses_and_no_active_chain(registry, robot):
    for pose in [np.eye(4), np.zeros((1, 4, 4)), np.full((1, 4, 4), np.nan)]:
        with pytest.raises(ValueError):
            raw_ik(robot, pose)
    overflow = np.eye(4); overflow[0, 3] = 1e40
    with pytest.raises(ValueError, match='float32'):
        raw_ik(robot, [overflow])
    gripper = registry.robot('libero_panda', 'gripper').motion_planning
    assert gripper.ik_joint_names == ()
    with pytest.raises(ValueError, match='no active IK joints'):
        raw_ik(gripper, [np.eye(4)])


def test_batch_gpu_required_no_silent_cpu_fallback(registry, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    model = registry.robot('libero_panda').motion_planning
    q = model.configuration(model.limits.mean(axis=1))
    for method, value in [(model.fk, [q]), (model.eefk, [q]),
                          (model.ik, [np.eye(4)])]:
        with pytest.raises(RuntimeError, match='CUDA'):
            method(value)
    assert np.asarray(model.native.eefk(q)).shape == (4, 4)  # CPU VAMP operations remain independent.
