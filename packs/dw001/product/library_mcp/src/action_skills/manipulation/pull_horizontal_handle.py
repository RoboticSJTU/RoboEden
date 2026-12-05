"""Open a horizontal slide by its exposed transverse bar and withdraw the hand."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from roboeden_action_tools.box_perception import box_points, geometry_masks
from ..contracts import BoxHint
from .place_in_open_container import _boxed_depth
from roboeden_action_tools.geometry import PlanningGeometry
from roboeden_action_tools.grasp_planning import plan_grasp
from roboeden_action_tools.motion import translation_tracks
from ._motion import compile_segments, planning_snapshot
from .grasp_with_vertical_lift import _grasp_settings


def _bar_candidates(points, up, outward, robot):
    # A box around an oblique handle can also contain the parallel drawer face.
    # Fit the forward-most continuous bar section before defining its tangent.
    forward = points @ outward
    bar = points[forward >= np.quantile(forward, .97) - .024]
    surface = bar - np.median(bar, axis=0)
    tangent = np.linalg.svd(surface - np.outer(surface @ up, up), full_matrices=False)[2][0]
    normal = np.cross(up, tangent)
    if normal @ outward < 0:
        normal *= -1
    coords = np.column_stack([bar @ normal, bar @ tangent, bar @ up])
    lo, hi = np.quantile(coords, [.02, .98], axis=0)
    middle = (hi + lo) / 2
    # Use the distal pad so the palm stays clear of the drawer front.
    pad = robot.get_parameters()["gripper"]["sweep"]["fingertip_depth"] - .012
    poses, scores, sources = [], [], []
    for position in (0.5, 0.32, 0.68):
        center = (middle[0] * normal + (lo[1] + position * (hi[1] - lo[1])) * tangent
                  + middle[2] * up)
        for angle in np.deg2rad(np.arange(0, 360, 15)):
            approach = -np.cos(angle) * up - np.sin(angle) * normal
            for flip in (-1, 1):
                sideways = tangent * flip
                grasp = np.eye(4)
                grasp[:3, :3] = np.column_stack([np.cross(sideways, approach), sideways, approach])
                grasp[:3, 3] = center - pad * approach
                poses.append(grasp)
                scores.append(float(.3 * np.sin(angle) - abs(position - .5)))
                sources.append(dict(camera_id="bar_axis", index=len(sources)))
    candidates = (np.array(poses), np.array(scores), sources, {})
    return bar, normal, candidates


def _handle_geometry(controller, request):
    snapshot = controller.capture_views()
    environment = controller.environment(snapshot)
    cloud = environment.pointcloud
    up = snapshot.T_world_root[2, :3]
    hints = {hint.camera_id: hint.bbox_xyxy for hint in request.target_hints}
    rows, eligible = box_points(snapshot, cloud, hints, camera_ids=controller.settings.target_camera_ids)
    centers = []
    for hint in request.target_hints:
        lo, hi = np.asarray(hint.bbox_xyxy).reshape(2, 2)
        mid, half = (lo + hi) / 2, .09 * (hi - lo)
        patch = _boxed_depth(snapshot, BoxHint(camera_id=hint.camera_id,
                            bbox_xyxy=tuple(np.r_[mid-half, mid+half])))
        if len(patch) >= 6:
            centers.append(np.median(patch, axis=0))
    if not centers:
        raise ValueError("handle_center_depth_missing")
    center = np.median(centers, axis=0)
    # Keep a support plane seen through the diagonal box out of the axis fit.
    # A short hint can seed the bar while the fused cloud supplies its full span.
    seed = cloud[rows]
    seed = seed[(abs((seed-center) @ up) < .025) & (np.linalg.norm(seed-center, axis=1) < .055)]
    if len(seed) < 8:
        raise ValueError("handle_depth_insufficient")
    points = seed
    for _ in range(3):
        flat = points - np.outer(points @ up, up)
        _, _, axes = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
        outward = np.cross(up, axes[0])
        if outward @ center > 0:
            outward *= -1
        delta = cloud-center
        band = (abs(delta @ outward) < .017) & (abs(delta @ up) < .023)
        band &= np.linalg.norm(delta, axis=1) < .3
        pool = np.flatnonzero(band)
        if len(pool) < 8:
            raise ValueError("handle_surface_missing")
        tree = cKDTree(cloud[pool])
        graph = tree.sparse_distance_matrix(tree, .012, output_type="coo_matrix")
        _, labels = connected_components(graph)
        dist, nearest = tree.query(center)
        if dist > .018:
            raise ValueError("handle_surface_disconnected")
        rows = pool[labels == labels[nearest]]
        points = cloud[rows]
        center = np.median(points, axis=0)
    horizontal = points - np.outer(points @ up, up)
    _, spread, axes = np.linalg.svd(horizontal - horizontal.mean(axis=0), full_matrices=False)
    if (len(points) < 12 or spread[0] < 2.2 * spread[1]
            or np.ptp(points @ up) < .003
            or np.ptp(points @ axes[0]) > .58):
        raise ValueError("horizontal_bar_shape_unverified")
    outward = np.cross(up, axes[0])
    if outward @ center > 0:
        outward *= -1
    masks = geometry_masks(snapshot, cloud, rows, eligible)
    controller.memory.record_observation(snapshot, {request.target_prompt: len(points)},
                                         controller.observation.step_index)
    controller.log.record("perception", dict(source_observation_id=snapshot.observation_id,
        bar_rows=len(points), span_m=float(np.ptp(points @ axes[0])), center=center.tolist(),
        outward=outward.tolist()))
    return snapshot, masks, points, environment, up, outward


def pull_horizontal_handle(controller, request):
    controller.set_phase("handle_perception")
    snapshot, masks, points, environment, up, outward = _handle_geometry(controller, request)
    robot = controller.robot
    points, outward, candidates = _bar_candidates(points, up, outward, robot)
    mp = robot.motion_planning
    planning = planning_snapshot(robot, snapshot, "open")
    opened = planning.configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, opened, context=environment.context):
        return dict(status="not_executed", reason="no_opening_connection")
    controller.set_phase("handle_pull_planning")
    settings = _grasp_settings(controller, request)
    solution, report = plan_grasp(
        robot, controller.generator, snapshot, masks, settings=settings, planning_state=planning,
        environment=environment, object_points=points, exit_directions=outward[None],
        provided_candidates=candidates,
        directory=controller.diagnostic_directory, timing=controller.timing, debug=controller.debug,
    )
    controller.log.record("planning", report)
    if solution is None:
        return dict(status="not_executed", reason="no_connected_horizontal_pull")
    released = solution["lift"][-1]
    final_contact = mp.eefk(released[None])[0]
    release_points = points + outward * settings["lift_m"]
    release_points = mp.filter_self_from_pointcloud(release_points, released, point_radius=environment.point_radius)
    clear = PlanningGeometry(robot, snapshot, np.vstack([solution["pointcloud"], release_points]),
                             [], point_radius=environment.point_radius)
    tangent = np.cross(up, outward)
    directions = [up]
    for elevation in np.deg2rad([65, 35, 5]):
        for azimuth in np.deg2rad(np.arange(0, 360, 30)):
            sideways = np.cos(azimuth) * outward + np.sin(azimuth) * tangent
            directions.append(np.sin(elevation) * up + np.cos(elevation) * sideways)
    targets = translation_tracks(final_contact, np.asarray(directions), .067, 8)
    retreat = mp.ik_track(targets, released, context=clear.context, num_retries=8)
    controller.log.record("withdrawal", dict(failures=retreat.failure_reasons.tolist(),
                                              valid=retreat.valid_indices.tolist()))
    if not len(retreat.valid_indices):
        return dict(status="not_executed", reason="no_post_release_clearance")
    path = retreat.valid_trajectories[0]
    commands, phases = compile_segments(controller, [
        ("open", opened[None], 1., 10), ("transit", solution["transit"], 1., 0),
        ("approach", solution["approach"], 1., 0), ("close", [], 0., 30),
        ("pull", solution["lift"], 0., 12), ("release", [], 1., 25),
        ("withdraw", path, 1., 0),
    ])
    return controller.execute_trajectory(commands, phases, gripper_phase="release",
                                        final_joints=path[-1], final_eef=mp.eefk(path[-1:])[0])
