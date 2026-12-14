"""Thread a held loop over a selected upturned hook and withdraw after release."""

from functools import partial

import numpy as np
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.place_planning import plan_placement

from ._motion import planning_snapshot
from .place_on_horizontal_surface import _execute_place


def _unit(axis):
    return axis / np.linalg.norm(axis)


def loop_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                    *, hook, loop, **kwargs):
    """Orient the measured aperture around the projected hook end.

    The contact endpoint is a free-space release above the hook shaft. Gravity
    seats the band; the entire hook stays in every collision check.
    """
    apex, seat, outward = (np.asarray(hook[key]) for key in ("tip", "seat", "outward"))
    center = np.asarray(loop["center_eef"])
    normal = _unit(np.asarray(loop["normal_eef"]))
    radial = np.asarray(loop["radial_eef"])
    radial = _unit(radial - normal * (radial @ normal))
    basis = np.stack((radial, np.cross(normal, radial), normal))
    transverse = _unit(np.cross(up, outward))
    inner_clearance = float(loop["radius_m"]) - float(hook["radius_m"]) - point_radius
    if inner_clearance <= 0:
        raise ValueError("hook_wider_than_loop")
    poses, gaps, samples = [], [], []
    for tilt in (0., 22.5, -22.5, 45., -45., 60.):
        a = np.deg2rad(tilt)
        axis = up * np.cos(a) + outward * np.sin(a)
        in_plane = _unit(np.cross(transverse, axis))
        rise = float((apex-seat) @ up)
        horizontal = apex - seat - rise * up
        # A low horizontal release catches the tip by gravity when either jaw
        # would touch its upturn during deeper threading. Sample outward as well
        # as inward offsets to keep fingers off the supporting shaft.
        sites = ((max(.012, rise * .48), -.45), (.006, 0.), (0., .45),
                 (-.010, .45), (-.020, 0.), (.005, -.95))
        for location, (vertical_depth, offset) in enumerate(sites):
            location_root = apex + offset * horizontal - up * vertical_depth
            delta = apex - location_root
            # Intersect a vertical falling line through the tip with the
            # aperture plane. During the drop the hook must remain in the hole.
            plane_hit = delta - up * (delta @ axis) / (up @ axis)
            if np.linalg.norm(plane_hit) > inner_clearance or (vertical_depth < 0 and abs(tilt) > 25):
                continue
            for sign in (1, -1):
                for roll in range(0, 360, 20):
                    az = np.deg2rad(roll)
                    toward_fingers = in_plane * np.cos(az) + transverse * np.sin(az)
                    oriented = sign * axis
                    rotation = np.column_stack((toward_fingers, np.cross(oriented, toward_fingers), oriented)) @ basis
                    pose = np.eye(4)
                    pose[:3,:3] = rotation
                    pose[:3,3] = location_root - rotation @ center
                    poses.append(pose)
                    gaps.append(max(.08, vertical_depth + loop["radius_m"] + .025))
                    samples.append(dict(site_index=location, tilt_deg=tilt, band_roll_deg=roll,
                                        face=sign, entry_depth_m=vertical_depth))
    if not poses:
        raise ValueError("no_clear_hook_entry")
    return np.asarray(poses), np.asarray(gaps), dict(
        approach_direction=up.tolist(), samples=samples, hook_aperture_clearance_m=inner_clearance)


def tilted_entry_candidates(environment, object_points, T_root_eef, attachment, up, point_radius,
                            *, hook, loop, jaw_axis, **kwargs):
    """Search tilted ring attitudes above the cap when the wrist cannot clear the branch.

    A vertical drop projects the aperture to an ellipse. Its minor radius
    must admit the measured tip section and the obstacle point margin.
    """
    apex = np.asarray(hook["tip"])
    center = np.asarray(loop["center_eef"])
    normal = _unit(np.asarray(loop["normal_eef"]))
    radial = _unit(np.asarray(loop["radial_eef"]))
    basis = np.stack((radial, np.cross(normal, radial), normal))
    toward = _unit(apex - up * (apex @ up))
    side = np.cross(up, toward)
    poses, gaps, samples = [], [], []
    for tilt in (15, 30, 40, 50, 60):
        a = np.deg2rad(tilt)
        if loop["radius_m"] * np.cos(a) <= hook["radius_m"] + point_radius:
            continue
        for heading in range(0, 360, 45):
            h = np.deg2rad(heading)
            axis = up*np.cos(a) + (toward*np.cos(h) + side*np.sin(h))*np.sin(a)
            transverse = _unit(np.cross(up, axis))
            along = np.cross(transverse, axis)
            for height in (.008, .020, .034):
                target = apex + up*height
                for face in (1, -1):
                    oriented = face * axis
                    for roll in range(0, 360, 30):
                        az = np.deg2rad(roll)
                        direction = along*np.cos(az) + transverse*np.sin(az)
                        rot = np.column_stack((direction, np.cross(oriented, direction), oriented)) @ basis
                        # With independently driven fingers, a tilted closing
                        # line lets both jaws travel together under the load.
                        # Put the currently offset grip on the downhill side
                        # so its aperture does not migrate across the hand.
                        bias = center @ jaw_axis
                        downhill = up @ rot @ jaw_axis
                        if abs(bias) > .004 and np.sign(bias)*downhill > .08:
                            continue
                        pose = np.eye(4)
                        pose[:3,:3] = rot
                        pose[:3,3] = target - rot @ center
                        poses.append(pose)
                        gaps.append(.046)
                        samples.append(dict(tilt_deg=tilt, heading_deg=heading, band_roll_deg=roll,
                                            face=face, entry_depth_m=-height))
    if not poses:
        raise ValueError("no_clear_hook_entry")
    return np.asarray(poses), np.asarray(gaps), dict(approach_direction=up.tolist(), samples=samples)


def hang_loop_on_hook(controller, request):
    from roboeden_action_tools.held_loop import observe_loop

    controller.set_phase("loop_and_hook_geometry")
    snapshot = controller.capture_views()
    try:
        payload, base, loop, refinement = observe_loop(controller, snapshot)
        controller.log.record("held_loop", refinement)
        return _place_on_hook(controller, request, snapshot, payload, base, loop)
    except ValueError as error:
        return dict(status="not_executed", reason=str(error))


def _place_on_hook(controller, request, snapshot, payload, base, loop):
    from roboeden_action_tools.hook_geometry import observe_hook

    scene = without(base.pointcloud, payload["cluster_points"])
    hook = observe_hook(snapshot, scene, request.destination_hints)
    controller.log.record("hook", {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in hook.items()
    })
    state = planning_snapshot(controller.robot, snapshot, "close")
    environment = PlanningGeometry(
        controller.robot, state, scene, payload["cluster_points"], point_radius=base.point_radius,
        updatable_pointcloud=True, attachment=payload["attachment"],
    )
    controller.set_phase("thread_loop_planning")
    gripper_root = controller.robot.gripper_root_poses(
        snapshot.configuration.configuration[None], T_world_root=snapshot.T_world_root)[0]
    jaw_axis = (snapshot.T_world_root[:3,:3] @ snapshot.T_root_eef[:3,:3]).T @ gripper_root[:3,0]
    for label, generate in (("planning", loop_candidates), ("tilted_entry_planning", tilted_entry_candidates)):
        solution, planning = plan_placement(
            controller.robot, state, config_path=controller.config_path, motion=controller.motion_settings,
            environment=environment, payload=payload, retreat_m=.095,
            candidate_generator=partial(generate, hook=hook, loop=loop, jaw_axis=jaw_axis), timing=controller.timing,
            directory=controller.diagnostic_directory, debug=controller.debug,
        )
        controller.log.record(label, planning)
        if solution is not None:
            solution["settle_before_release"] = generate is tilted_entry_candidates
            break
    if solution is None:
        return dict(status="not_executed", reason=planning.get("reason", "no_connected_hook_placement"))
    return _execute_place(controller, payload, solution)
