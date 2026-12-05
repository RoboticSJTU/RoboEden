"""Transfer an open headband around a crossbar, lower, release and leave."""

import numpy as np
from scipy.spatial.transform import Rotation

from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.place_planning import plan_placement
from ._motion import planning_snapshot
from .place_on_horizontal_surface import _execute_place


def _arch_attachment(points, eef, cell):
    """Occupied surface voxels preserve the space between the band and earcups."""
    local = (points - eef[:3, 3]) @ eef[:3, :3]
    voxels = np.unique(np.floor(local / cell).astype(int), axis=0)
    centers = (voxels + .5) * cell
    spheres = np.column_stack((centers, np.full(len(centers), np.sqrt(3) * cell / 2 + .002)))
    return dict(spheres=spheres, T_eef_object=np.eye(4))


def _basis(normal, upward):
    normal = np.array(normal, float) / np.linalg.norm(normal)
    upward = upward - np.dot(upward, normal) * normal
    upward = upward / np.linalg.norm(upward)
    return np.column_stack((normal, np.cross(upward, normal), upward))


def _hang_candidates(g, observed, settings):
    up = observed.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    eef = observed.T_root_eef
    current = _basis(g["arch_normal"], g["arch_up"])
    local_frame = eef[:3, :3].T @ current
    seat = (g["arch_apex"] - eef[:3, 3]) @ eef[:3, :3]
    poses, descriptions, rises, directions = [], [], [], []
    shell = (g["actual_points"] - eef[:3,3]) @ eef[:3,:3]
    for site_id, site in enumerate(g["sites"]):
        for sign in (-1, 1):
            for skew_deg in (0, -20, 20, -40, 40):
                normal = Rotation.from_rotvec(up * np.radians(skew_deg)).apply(sign * g["bar_axis"])
                for tilt_deg in (0, -18, 18):
                    upright = Rotation.from_rotvec(normal * np.radians(tilt_deg)).apply(up)
                    orientation = _basis(normal, upright) @ local_frame.T
                    pose = np.eye(4)
                    pose[:3, :3] = orientation
                    pose[:3, 3] = site + settings.release_clearance_m * up - orientation @ seat
                    # Complete gross wrist rotation with both cups above the
                    # crossbar, then lower on a connected fixed-attitude track.
                    low = np.min((shell - seat) @ orientation.T @ up)
                    strokes = [(up, max(settings.approach_m, -low + .022))]
                    # Thread the open arch over the nearest tip, on a rising
                    # diagonal. The hover lies beyond the guarded end and the
                    # tip passes through the interior while lowering to seat.
                    if g["post_estimate"] is not None and len(g["guard"]):
                        axial = np.sign((site-g["post_estimate"]) @ g["bar_axis"]) * g["bar_axis"]
                        run = max(.045, np.quantile((g["guard"]-site) @ axial, .99) + .035)
                        for slope in (.42, .85):
                            delta = run * (axial + slope * up)
                            strokes.append((delta/np.linalg.norm(delta), np.linalg.norm(delta)))
                    for direction, distance in strokes:
                        directions.append(direction)
                        rises.append(distance)
                        poses.append(pose)
                        descriptions.append(dict(site_index=site_id, polarity=sign, skew_deg=skew_deg,
                                                 tilt_deg=tilt_deg, approach_root=direction.tolist(),
                                                 release_clearance_m=settings.release_clearance_m))
    if not poses:
        raise ValueError("no_visible_hanging_site")
    return np.asarray(poses), np.asarray(rises), dict(samples=descriptions, approach_directions_root=np.asarray(directions))


def _hanging_retreats(poses, observed, bar_axis):
    # Pull away along the approaching fingers after opening. Grazing variations
    # and directions away from the stand can help clear a neighboring earcup.
    up = observed.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    approach = -poses[:, :3, 2]
    directions = [up, bar_axis, -bar_axis]
    for bias in (0., .35, -.25):
        rays = approach + bias * up
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        directions.extend(rays)
    directions = np.asarray(directions)
    _, first = np.unique(np.round(directions, 3), axis=0, return_index=True)
    return directions[np.sort(first)]


def hang_headband_on_crossbar(controller, request):
    from .hang_geometry import hang_geometry
    controller.set_phase("held_arch_geometry")
    observed = controller.capture_views()
    prior = controller.memory.payload(observed.T_root_eef)
    base = controller.environment(observed)
    g = hang_geometry(observed, base.pointcloud, prior["object_points"], request.destination_hints, request.held_hints)
    points = np.asarray(g.get("actual_points", prior["object_points"]))
    if len(points) < 8:
        return dict(status="not_executed", reason="held_arch_geometry_insufficient")
    attachment = _arch_attachment(points, observed.T_root_eef, controller.settings.shell_cell_m)
    payload = dict(prior, object_points=points, cluster_points=points, support_points=points,
                   attachment=attachment)
    snapshot = planning_snapshot(controller.robot, observed, "close")
    # Full robot/stand geometry is active throughout transit, lowering and opening.
    # A small drop onto the bar allows intended final support without removing it.
    scene = without(base.pointcloud, points)
    if len(g["guard"]):
        scene = np.vstack((scene, g["guard"]))
    environment = PlanningGeometry(controller.robot, snapshot, scene, points,
                                   point_radius=base.point_radius, updatable_pointcloud=True,
                                   attachment=attachment)
    controller.log.record("hang_geometry", dict(
        **{k: np.asarray(g[k]).tolist() for k in ("arch_apex", "arch_up", "arch_normal", "bar_axis", "sites")},
        visible_depth_matches=g["visible_depth_matches"], correction_root=g["visible_correction"].tolist(),
        post_estimate=None if g["post_estimate"] is None else g["post_estimate"].tolist(),
        reflected_support_points=len(g["guard"]), shell_points=len(points), shell_spheres=len(attachment["spheres"]),
        archived_geometry_source=prior["evidence"]["geometry"],
    ))
    controller.set_phase("hang_planning")
    candidates = _hang_candidates(g, observed, controller.settings)
    solution, diagnostics = plan_placement(
        controller.robot, snapshot, config_path=controller.config_path, motion=controller.motion_settings,
        environment=environment, payload=payload, opening_candidates=candidates,
        retreat_m=controller.settings.retreat_m,
        retreat_directions_root=_hanging_retreats(candidates[0], observed, g["bar_axis"]),
        timing=controller.timing,
        directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning", diagnostics)
    if solution is None:
        return dict(status="not_executed", reason=diagnostics.get("reason", "no_complete_hanging_path"))
    return dict(_execute_place(controller, payload, solution, settle=True), selected=diagnostics["selected_sample"])
