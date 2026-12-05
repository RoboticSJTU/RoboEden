"""Orient and release a held object end-first into a visible upright round opening."""
import numpy as np

from roboeden_action_tools.box_perception import box_points
from roboeden_action_tools.geometry import PlanningGeometry, without
from roboeden_action_tools.insertion import insertion_candidates
from roboeden_action_tools.place_planning import plan_placement
from roboeden_action_tools.rim_geometry import estimate_rim
from roboeden_action_tools.rim_center import held_rim_center
from ._motion import planning_snapshot
from .place_on_horizontal_surface import _execute_place, _observe_payload


def place_in_open_container(controller, request):
    observed = controller.capture_views()
    controller.set_phase("held_geometry")
    payload, refinement, base = _observe_payload(controller, observed)
    held_center = held_rim_center(observed, payload)
    extent = payload["support_points"]
    if held_center is not None:
        # A symmetric sidewall gives a present center even when the gripper
        # obscures one side of the carried object. Register the grasp-time
        # footprint to that center before predicting a free fall.
        prior = controller.memory.payload(observed.T_root_eef)["support_points"]
        prior_center = (prior.max(axis=0) + prior.min(axis=0)) / 2
        extent = np.vstack((payload["cluster_points"], prior + held_center - prior_center))
        refinement["held_center_root"] = held_center.tolist()
    snapshot = planning_snapshot(controller.robot, observed, "close")
    scene = without(base.pointcloud, payload["cluster_points"])
    environment = PlanningGeometry(controller.robot, snapshot, scene, payload["cluster_points"],
                                   point_radius=base.point_radius, updatable_pointcloud=True,
                                   attachment=payload["attachment"])
    hints = {hint.camera_id: hint.bbox_xyxy for hint in request.destination_hints}
    rows, _ = box_points(observed, scene, hints, camera_ids=controller.settings.target_camera_ids)
    up = observed.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    controller.set_phase("destination_perception")
    try:
        center, radius, rim = estimate_rim(scene[rows], up)
        controller.log.record("opening", dict(center_root=center.tolist(), radius_m=radius,
                                               fit=rim, boxed_points=len(rows)))
        candidates = insertion_candidates(extent, observed.T_root_eef, center, radius, up,
                                          held_center=held_center)
    except ValueError as error:
        return dict(status="not_executed", reason=str(error))
    controller.set_phase("insertion_planning")
    solution, diagnostics = plan_placement(
        controller.robot, snapshot, config_path=controller.config_path,
        motion=controller.motion_settings, environment=environment, payload=payload,
        opening_candidates=candidates, retreat_m=controller.settings.retreat_m,
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning", diagnostics)
    if solution is None:
        return dict(status="not_executed", reason=diagnostics.get("reason", "no_complete_insertion_path"))
    return dict(_execute_place(controller, payload, solution, settle=True), refinement=refinement,
                destination=request.destination, planning=dict(selected=diagnostics["selected_sample"]))
