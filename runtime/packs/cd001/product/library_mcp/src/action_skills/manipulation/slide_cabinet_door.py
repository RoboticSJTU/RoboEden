"""Open a cabinet with a laterally sliding panel and a projecting vertical handle."""

import numpy as np

from roboeden_action_tools.box_perception import box_masks, box_points, geometry_masks
from roboeden_action_tools.perception import mask_world_points
from roboeden_action_tools.geometry import PlanningGeometry
from roboeden_action_tools.grasp_planning import plan_grasp

from ._motion import compile_segments, planning_snapshot
from .grasp_with_vertical_lift import _grasp_settings
from roboeden_action_tools.motion import translation_tracks



def fit_panel_points(panel_points, up, camera_position):
    """Find the dominant visible vertical plane in the full panel box."""
    if len(panel_points) < 60:
        raise ValueError("insufficient_panel_depth")
    # Fit vertical planes on original-depth samples. Voxelized points at the
    # shelf lips can sit several mm closer to the rail than the physical lip.
    sample = panel_points[::max(1, len(panel_points)//2000)]
    pairs = np.random.default_rng(0).integers(len(sample), size=(96, 2))
    normals = np.cross(sample[pairs[:, 1]] - sample[pairs[:, 0]], up)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > .04
    if not keep.any():
        raise ValueError("panel_plane_unresolved")
    normals = normals[keep] / lengths[keep,None]
    anchors = sample[pairs[keep, 0]]
    residual = np.abs(sample @ normals.T - np.sum(anchors*normals, axis=1))
    index = np.argmax((residual < .0008).sum(axis=0))
    normal_fit = normals[index]
    normal = normal_fit if normal_fit @ (camera_position-anchors[index]) >= 0 else -normal_fit
    right = np.cross(up, normal)
    surface = panel_points[np.abs((panel_points-anchors[index]) @ normal) < .001]
    center = surface.mean(axis=0)
    return normal, center, surface


def measure_panel(cloud, surface, geometry, *, close_left=False):
    """Determine panel extents and check the complete translation sweep."""
    center, up, normal = geometry["front"], geometry["up"], geometry["normal"]
    right = np.cross(up, normal)
    relative = cloud-center
    depth = relative @ normal
    side = relative @ right
    height = relative @ up
    surface_side = (surface-center) @ right
    surface_height = (surface-center) @ up
    quarter, three_quarters = np.quantile(surface_height, [.25, .75])
    middle = (surface_height > quarter) & (surface_height < three_quarters)
    lo, hi = np.quantile(surface_side[middle], [.001, .999])
    inner = (surface_side > lo+.015) & (surface_side < hi-.015)
    bottom, top = np.quantile(surface_height[inner], [.001, .999])
    width = hi-lo
    if width < .06 or top-bottom < .06:
        raise ValueError("panel_extents_unresolved")
    # The travel of a two-bay bypass panel ends one panel width away.
    # Compare the complete moving face and projecting handle with the static
    # scene throughout that translation, allowing contact with its thin rail guides.
    in_panel = ((side > lo-.006) & (side < hi+.006)
                & (height > bottom-.006) & (height < top+.006))
    face_mask = in_panel & (depth > -.016) & (depth < .006)
    handle_offset = cloud-geometry["center"]
    # The handle box identifies its grip section. Extend along the projected
    # bar axis within the panel to include its mounts and curved ends.
    handle_side = handle_offset @ right
    bar = cloud[geometry["knob"]]
    bar_width = np.ptp(bar @ right)
    handle_mask = (in_panel & (abs(handle_side) < max(.012, bar_width))
                   & (depth >= -.003) & (depth < depth[geometry["knob"]].max()+.008))
    moving = face_mask | handle_mask
    travel = width
    if close_left:
        # Locate the left end of the guide from the observed upper fascia.
        # A partially displaced panel has less than one full width to return.
        fascia = ((height > top-.012) & (height < top+.022)
                  & (depth < -.005) & (depth > -.065)
                  & (side > lo-width*1.15) & (side < hi+width*.4))
        if np.count_nonzero(fascia) < 20:
            raise ValueError("cabinet_left_guide_unresolved")
        destination = np.quantile(side[fascia], .002)
        travel = min(width, lo-destination)
        if travel < .01:
            raise ValueError("panel_already_at_left_guide")
    delta = -travel if close_left else travel
    low_sweep, high_sweep = min(delta, 0.), max(delta, 0.)
    swept_face = ((side >= lo+low_sweep) & (side <= hi+high_sweep)
                  & (height > bottom+.003) & (height < top-.003)
                  & (depth > -.010) & (depth < .003))
    protruding = handle_mask & (depth > .006)
    swept_bar = ((side > side[protruding].min()+low_sweep) & (side < side[protruding].max()+high_sweep)
                 & (height > height[protruding].min()) & (height < height[protruding].max())
                 & (depth > .006) & (depth < depth[protruding].max()))
    return right, moving, travel, ~moving & (swept_face | swept_bar), top-bottom


def slide_cabinet_door_right(controller, request):
    return _slide_panel(controller, request, close_left=False)


def slide_cabinet_door_left(controller, request):
    return _slide_panel(controller, request, close_left=True)


def _slide_panel(controller, request, *, close_left):
    controller.set_phase("door_geometry")
    robot = controller.robot
    snapshot = controller.capture_views()
    environment = controller.environment(snapshot)
    cloud = environment.pointcloud
    panel_boxes = {h.camera_id:h.bbox_xyxy for h in request.panel_hints}
    masks = box_masks(snapshot, panel_boxes, camera_ids=panel_boxes.keys())
    world = np.concatenate([mask_world_points(snapshot.images[name], masks[name])[1] for name in panel_boxes])
    panel_points = (world - snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]
    up = snapshot.T_world_root[2, :3]
    frame = snapshot.images[request.panel_hints[0].camera_id]
    camera = (frame.T_world_camera[:3, 3]-snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]
    normal, front, panel_points = fit_panel_points(panel_points, up, camera)
    knob_boxes = {h.camera_id:h.bbox_xyxy for h in request.target_hints}
    rows, eligible = box_points(snapshot, cloud, knob_boxes)
    protrusion = (cloud[rows]-front) @ normal
    knob = rows[(protrusion > .012) & (protrusion < .085)]
    if len(knob) < 8:
        return dict(status="not_executed", reason="no_protruding_handle_depth")
    geom = dict(up=up, normal=normal, front=front, center=np.median(cloud[knob],axis=0), knob=knob,
                masks=geometry_masks(snapshot, cloud, knob, eligible))
    right, moving, travel, blocked, panel_height = measure_panel(cloud, panel_points, geom, close_left=close_left)
    direction = -right if close_left else right
    controller.log.record("door_geometry", dict(source_observation_id=snapshot.observation_id,
        front=geom["front"].tolist(), handle_center=geom["center"].tolist(),
        right=right.tolist(), front_normal=geom["normal"].tolist(), handle_points=len(geom["knob"]),
        travel_m=travel, panel_height=panel_height, moving_points=int(moving.sum()), sweep_blocked=int(blocked.sum())))
    if blocked.any():
        return dict(status="not_executed", reason="door_sweep_obstructed")
    state = planning_snapshot(robot, snapshot, "open")
    mp = robot.motion_planning
    opened = state.configuration.configuration
    if not mp.validate_observed_motion(snapshot.joints, opened, context=environment.context):
        return dict(status="not_executed", reason="no_opening_connection")
    controller.set_phase("door_grasp_planning")
    settings = _grasp_settings(controller, request)
    settings.update(lift_m=0., grasp_orientation_weight=0.)
    spacing = controller.motion_settings["track_spacing_m"]
    stationary = cloud[~moving]
    sliding = PlanningGeometry(robot, snapshot, stationary, [], point_radius=environment.point_radius)
    shifted = np.vstack((stationary, cloud[moving] + travel * direction))
    released = PlanningGeometry(robot, snapshot, shifted, [], point_radius=environment.point_radius)

    def continue_grasps(approaches):
        contacts = np.stack([path[-1] for path in approaches])
        poses = mp.eefk(contacts)
        steps = int(np.ceil(travel / spacing))
        grids = np.stack([translation_tracks(pose, direction[None], travel, steps)[0] for pose in poses])
        tracks = mp.ik_track(grids, contacts, context=sliding.context, num_retries=1)
        slots = tracks.valid_indices[:, 0]
        reasons, counts = np.unique(tracks.failure_reasons, return_counts=True)
        info = dict(slide_candidates=len(grids), slide_successes=len(slots),
                    slide_reasons={str(k): int(v) for k, v in zip(reasons, counts)})
        if not len(slots):
            return None, {}, info
        slides = tracks.valid_trajectories
        ends = slides[:, -1]
        starts = mp.eefk(np.stack([approaches[k][0] for k in slots]))
        outward = starts[:, :3, 3] - poses[slots, :3, 3]
        outward /= np.linalg.norm(outward, axis=1)[:, None]
        distance = settings["approach_m"]
        retreats = np.stack([translation_tracks(pose, ray[None], distance, int(np.ceil(distance / spacing)))[0]
                             for pose, ray in zip(mp.eefk(ends), outward)])
        result = mp.ik_track(retreats, ends, context=released.context, num_retries=1)
        info["withdraw_successes"] = len(result.valid_indices)
        if not len(result.valid_indices):
            return None, {}, info
        first = result.valid_indices[0, 0]
        return int(slots[first]), dict(slide=slides[first], retreat=result.valid_trajectories[0]), info

    solution, details = plan_grasp(robot, controller.generator, snapshot, geom["masks"],
        settings=settings, environment=environment, planning_state=state, object_points=cloud[geom["knob"]],
        connected_continuation=continue_grasps,
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning", details)
    if solution is None:
        return dict(status="not_executed", reason="no_connected_handle_slide")
    approach, slide, retreat = (solution[name] for name in ("approach", "slide", "retreat"))
    commands, phases = compile_segments(controller, [
        ("open", opened[None], 1., 10), ("transit", solution["transit"], 1., 0),
        ("approach", approach, 1., 0), ("close", [], 0., 30),
        ("slide_left" if close_left else "slide_right", slide, 0., 10), ("release", [], 1., 20), ("withdraw", retreat, 1., 0),
    ])
    return controller.execute_trajectory(commands, phases, gripper_phase="release",
        final_joints=retreat[-1], final_eef=mp.eefk(retreat[-1:])[0])
