"""Align a held disk with a depth-localized free rack slot and seat it."""

import numpy as np
from roboeden_action_tools.dish_racking import rack_candidates, rank_rim_carries, direct_rim_carries
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.place_planning import plan_placement

from ._motion import planning_snapshot
from .place_in_open_container import _boxed_depth
from .place_on_horizontal_surface import _execute_place, _observe_payload


def _rod_patch(snapshot, hint, up):
    points = _boxed_depth(snapshot, hint)
    if len(points) < 6:
        raise ValueError("rack_rod_depth_insufficient")
    # Reject the shelf and background visible beside the rod in a small box.
    height = points @ up
    surface = np.quantile(height, .88)
    patch = points[np.abs(height - surface) < .005]
    if len(patch) < 5:
        raise ValueError("rack_rod_depth_insufficient")
    return patch


def rack_slot(snapshot, request):
    up = snapshot.T_world_root[2, :3]
    first, second, rail = [_rod_patch(snapshot, hint, up) for hint in (
        request.first_divider_hint, request.second_divider_hint, request.rail_hint)]
    tips = np.stack((np.median(first, axis=0), np.median(second, axis=0)))
    vector = tips[1] - tips[0]
    level_error = vector @ up
    across = vector - level_error * up
    pitch = np.linalg.norm(across)
    height = np.quantile(rail @ up, .85)
    free_height = tips.mean(axis=0) @ up - height
    if pitch < .012 or free_height < .012 or abs(level_error) > .25 * pitch:
        raise ValueError("rack_slot_geometry_inconsistent")
    across /= pitch
    axis = np.cross(up, across)
    center = tips.mean(axis=0)
    center += (height - center @ up) * up
    # Inner sampled surfaces give the clear span between divider rods.
    gap = np.quantile(second @ across, .05) - np.quantile(first @ across, .95)
    return dict(center_root=center.tolist(), axis_root=axis.tolist(), gap_m=float(gap),
                top_points=tips.tolist(), divider_height_m=float(free_height),
                rail_patch=np.median(rail, axis=0).tolist())


def seat_plate_in_rack(controller, request):
    controller.set_phase("rack_slot_perception")
    observed = controller.capture_views()
    try:
        slot = rack_slot(observed, request)
    except ValueError as error:
        return dict(status="not_executed", reason=str(error))
    controller.log.record("rack_slot", slot)
    payload, refinement, base = _observe_payload(controller, observed)
    # A disk may pivot about its rim after lift. Fit orientation to the
    # refreshed disk surface, keeping only compatible hidden extent for transit.
    if refinement["rebuilt"]:
        current = payload["object_points"]
        _, _, axes = np.linalg.svd(current - current.mean(axis=0), full_matrices=False)
        depths = current @ axes[2]
        prior = payload["support_points"]
        coordinates = prior @ axes[2]
        within = (coordinates >= depths.min() - .004) & (coordinates <= depths.max() + .004)
        extent = np.unique(np.vstack((current, prior[within])), axis=0)
        payload["attachment"] = controller.robot.points_to_attachment(
            extent, context=observed, config_path=controller.config_path)
    payload["support_points"] = payload["object_points"]
    scene = without(base.pointcloud, payload["cluster_points"])
    snapshot = planning_snapshot(controller.robot, observed, "close")
    env = PlanningGeometry(controller.robot, snapshot, scene, payload["cluster_points"],
                           point_radius=base.point_radius, updatable_pointcloud=True,
                           attachment=payload["attachment"])
    controller.set_phase("rack_seating_plan")
    solution, planning = plan_placement(
        controller.robot, snapshot, config_path=controller.config_path, motion=controller.motion_settings,
        environment=env, payload=payload, directory=controller.diagnostic_directory,
        gripper_vertices=controller.generator.collision_vertices(), timing=controller.timing,
        retreat_m=controller.settings.retreat_m, debug=controller.debug,
        candidate_generator=rack_candidates(slot), rank_transits=rank_rim_carries,
        direct_carry=direct_rim_carries)
    controller.log.record("planning", planning)
    if solution is None:
        reason = planning.get("reason", "no_connected_rack_seating_path")
        return dict(status="not_executed", reason=reason, refinement=refinement)
    return _execute_place(controller, payload, solution)
