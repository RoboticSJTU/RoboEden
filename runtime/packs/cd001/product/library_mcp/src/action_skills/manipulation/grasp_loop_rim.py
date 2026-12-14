"""Lift a flat annulus by its wall or by a tangential chord of its rim."""
from dataclasses import replace
import numpy as np

from roboeden_action_tools.grasp_planning import plan_grasp
from roboeden_action_tools.held_loop import _aperture
from .grasp_with_vertical_lift import _execute_pick, _grasp_settings


def grasp_loop_rim(controller, request):
    controller.memory.forget_held(controller.robot)
    controller.set_phase("rim_grasp_planning")
    try:
        snapshot, masks, points, environment, _ = controller.acquire_target(request)
        up = snapshot.T_world_root[2, :3]
        center, normal, inner = _aperture(points, up)
    except (ValueError, np.linalg.LinAlgError) as error:
        return dict(status="not_executed", reason=str(error))
    if abs(normal @ up) < .94:
        return dict(status="not_executed", reason="loop_not_flat")
    displacement = points - center
    radial = displacement - (displacement @ up)[:, None] * up
    outer = np.quantile(np.linalg.norm(radial, axis=1), .96)
    if inner >= outer or inner < .007:
        return dict(status="not_executed", reason="loop_opening_unresolved")
    # Start with the inside pad at the aperture centre and the opposite pad
    # beyond the outer wall. The inside finger extends behind its pad.
    inside_pad = .28 * inner
    outside_pad = outer + .006
    controller.log.record("rim_geometry", dict(center=center.tolist(), inner_radius_m=inner,
        outer_radius_m=outer, inside_pad_m=inside_pad, outside_pad_m=outside_pad))
    for mode in ("interior", "diameter", "exterior_chord"):
        result = _try_rim(controller, request, snapshot, masks, points, environment, up, center,
                          radial, inner, outer, inside_pad, outside_pad, mode)
        if result is not None:
            return result
    return dict(status="not_executed", reason="no_connected_rim_grasp")


def _try_rim(controller, request, snapshot, masks, points, environment, up, center, radial,
             inner, outer, inside_pad, outside_pad, mode):
    robot = controller.robot
    profile = robot.get_parameters()
    gripper = profile["gripper"]
    sweep = gripper["sweep"]
    open_width = outside_pad - inside_pad
    if mode != "interior":
        open_width = min(2*outer + .024, sweep["extents_open"][0])
    opening = open_width / sweep["extents_open"][0]
    if opening > 1.0:
        return dict(status="not_executed", reason="rim_exceeds_finger_span")
    q = snapshot.configuration.configuration.copy()
    for name in profile.get("planning_gripper_joint_names", profile["gripper_joint_names"]):
        lo, hi = gripper["close"][name], gripper["open"][name]
        q[robot.joint_names.index(name)] = lo + opening * (hi - lo)
    state = replace(snapshot, configuration=replace(snapshot.configuration, configuration=q))
    if not robot.motion_planning.validate_observed_motion(snapshot.joints, q, context=environment.context):
        return dict(status="not_executed", reason="no_opening_connection")
    top = np.quantile(points @ up, .98)
    x0 = radial[np.argmax(np.linalg.norm(radial, axis=1))]
    x0 = x0 / np.linalg.norm(x0)
    y0 = np.cross(up, x0)
    poses, scores, sources = [], [], []
    for azimuth in range(0, 360, 10):
        a = np.deg2rad(azimuth)
        x = np.cos(a)*x0 + np.sin(a)*y0
        tangent = np.cross(up, x)
        for tilt in (0, 12, -12, 24, -24, 36, -36):
            b = np.deg2rad(tilt)
            z = -np.cos(b)*up + np.sin(b)*tangent
            pose = np.eye(4)
            pose[:3,:3] = np.column_stack((x, np.cross(z,x), z))
            # The calibrated sweep end is the distalmost finger point.
            # Sample above the support with a few mm of overlap below the top.
            tip = center + .5*(inside_pad+outside_pad)*x + (top - center@up - .004)*up
            if mode == "diameter":
                # Opposed outer walls keep the closing force through the loop center.
                # Keep the fingertips above the observed support while overlapping
                # enough wall height to resist rolling during withdrawal.
                if abs(tilt) > 24:
                    continue
                tip = center + (top - center @ up - .009) * up
            if mode == "exterior_chord":
                # Close tangentially about an off-centre chord. This leaves a
                # clear sector of the measured aperture with both jaws outside.
                # A vertical approach permits a wider chord with opposing pad
                # normals. Oblique jaws need additional aperture clearance near
                # the fingertip heels on the high side of the band.
                offset = .40 * outer if tilt == 0 else .68 * outer
                tip = center + offset*tangent + (top - center@up - .007)*up
            pose[:3,3] = tip - sweep["fingertip_depth"]*z
            poses.append(pose)
            scores.append(1.)
            sources.append(dict(camera_id="annulus_geometry", index=len(sources)))
    controller.log.record(mode, dict(open_width_m=open_width, mode=mode))
    solution, planning = plan_grasp(robot, None, snapshot, masks,
        settings=_grasp_settings(controller, request), environment=environment, planning_state=state,
        object_points=points, geometric_candidates=(np.array(poses), np.array(scores), sources),
        timing=controller.timing, directory=controller.diagnostic_directory, debug=controller.debug)
    controller.log.record("planning_" + mode, planning)
    if solution is None:
        return None
    return _execute_pick(controller, request.target_prompt, snapshot, points, q, solution, opening)
