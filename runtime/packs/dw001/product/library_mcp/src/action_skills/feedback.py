"""Planner-facing status and phase-labeled RGB images; diagnostics stay in the action log."""

import base64
import io
import json
from PIL import Image
from mcp.types import ImageContent, TextContent
from roboeden_runtime.observation import png_bytes

REASONS = {
    "unstable_rim_carry_path": "The available routes would tip the rim-held plate excessively. A different clear slot or rack view can change the approach.",
    "rack_rod_depth_insufficient": "The selected rod surface lacks usable depth. Box a visible section of each upper divider and a lower support rail.",
    "rack_slot_geometry_inconsistent": "The selected divider tops and lower support do not define one rack slot. Inspect their relative heights and spacing.",
    "planning_timeout": "Planning timed out before trajectory submission; no action was executed.",
    "target_geometry_ambiguous": "Multiple depth clusters match the box. Tighten the box or use another current view; no action was executed.",
    "episode_ended": "The current simulation episode has ended; no action was executed.",
    "target_depth_insufficient": "The target has insufficient usable depth; no motion trajectory could be generated.",
    "destination_depth_insufficient": "The destination surface has insufficient usable depth; placement was not executed.",
    "no_opening_connection": "No feasible connection with the gripper open was found; grasping was not executed.",
    "no_complete_pick_path": "No complete grasp-and-lift trajectory was found; no action was executed.",
    "no_complete_place_path": "No complete placement-and-retreat trajectory was found; no action was executed.",
    "table_plane_not_found": "No usable near-horizontal support surface was found in the target region; placement was not executed.",
    "payload_footprint_outside_opening": "The observed opening does not contain a placement site large enough for the held object. Check the full accessible opening and its rim in the current views.",
    "no_observed_table_site": "No usable placement site was sampled from the current observation; placement was not executed.",
    "support_geometry_degenerate": "The target support geometry is insufficient to generate placement sites; placement was not executed.",
    "release_height_exceeds_allowance": "The sampled placement poses did not satisfy gripper clearance requirements; placement was not executed.",
    "no_complete_place_retreat_path": "A placement path was feasible, but no post-release retreat path was found; no action was executed.",
    "no_view_path": "No feasible trajectory satisfied the current observation configuration; no motion was executed.",
    "no_wrist_camera": "The current robot has no configured wrist camera; no motion was executed.",
    "no_usable_depth_interval": "The observation-distance configuration has no usable interval; no motion was executed.",
    "trajectory_interrupted": "Trajectory execution was interrupted; the robot or grasp state may have changed.",
}
PHASES = {
    "request": "The target description or bounding-box hint is invalid; no action was executed.",
    "read_observation": "The current observation could not be read; no action was executed.",
    "configuration": "Skill configuration could not be loaded; no action was executed.",
    "initialize": "Skill initialization failed; no action was executed.",
    "target_perception": "Target localization or geometry extraction failed; no action was executed.",
    "held_geometry": "Held-object memory or geometry processing failed; placement was not executed.",
    "destination_perception": "Destination-surface localization failed; no action was executed.",
    "pick_planning": "Grasp planning encountered an error; no action was executed.",
    "place_planning": "Placement planning encountered an error; no action was executed.",
    "view_planning": "Observation-motion planning encountered an error; no action was executed.",
}


def explanation(result, phase):
    if result.get("reason") == "automatic_return_incomplete":
        return "The manipulation trajectory completed, but the automatic return to the configured ready pose did not complete. Assess the final images before continuing."
    if result["status"] == "completed":
        return None
    if result["status"] == "partial":
        return "The action did not finish completely; the robot or grasp state may have changed. Assess the images."
    if str(result.get("reason", "")).startswith("No held-object estimate"):
        return "There is no current held-object memory; placement was not executed."
    return REASONS.get(result.get("reason"), PHASES.get(phase, "No action was executed; the skill encountered an error."))


def _transport_image(rgb, png, budget):
    """Preserve normalized coordinates while fitting the planner's multimodal reply."""
    if len(png) <= budget:
        return png, "image/png"
    image = Image.fromarray(rgb)
    while True:
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=90)
        if out.tell() <= budget:
            return out.getvalue(), "image/jpeg"
        scale = min(.9, (budget / out.tell()) ** .5 * .95)
        size = tuple(max(1, round(side * scale)) for side in image.size)
        if size == image.size:
            raise ValueError("Planner image budget is too small")
        image = image.resize(size, Image.Resampling.LANCZOS)


def _image_group(label, observation, camera_names, log, budget):
    """Keep a phase heading and each camera label adjacent to their images."""
    blocks = [TextContent(type="text", text=f"Observation: {label}")]
    records, errors = [], []
    prefix = "before_return" if label == "before_return" else "final"
    for index, camera in enumerate(observation.images if observation is not None else ()):
        if camera.name not in camera_names:
            continue
        try:
            data = png_bytes(camera.rgb)
            filename = f"{prefix}_camera_{index}.png"
            log.write(lambda: (log.directory / filename).write_bytes(data))
            preview, mime = _transport_image(camera.rgb, data, budget)
            blocks.extend([
                TextContent(type="text", text=f"Camera: {camera.name}"),
                ImageContent(type="image", data=base64.b64encode(preview).decode(), mimeType=mime),
            ])
            records.append(dict(camera_id=camera.name, file=filename))
        except Exception as error:
            errors.append(dict(group=label, camera_id=camera.name, error=repr(error)))
    return blocks, records, errors


def planner_reply(result, phase, observation, log, observation_error=None, *, camera_names=(),
                  before_return=None):
    status = result["status"]
    reason = explanation(result, phase)
    triggered = result.get("return_boundary", {}).get("triggered", False)
    final_label = "after_return" if triggered else "final"
    groups = [("before_return", before_return)] if triggered else []
    groups.append((final_label, observation))
    # Oversize MCP responses become truncated text at 1 MiB. Budget for all
    # phase-labeled cameras including base64 expansion, text, and JSON framing.
    budget = (720 * 1024) // max(1, len(groups) * len(camera_names))
    images, records, image_errors = [], {}, []
    for label, snapshot in groups:
        blocks, views, errors = _image_group(label, snapshot, camera_names, log, budget)
        records[label] = views
        images.extend(blocks)
        image_errors.extend(errors)
        if not views or errors or set(camera_names) != {view["camera_id"] for view in views}:
            reason = (reason + " " if reason else "") + f"Incomplete {label} camera images."
            if status == "completed":
                status = "partial"
    public = dict(status=status)
    if result.get("refinement", {}).get("geometry_source") == "propagated_grasp_memory":
        public["held_geometry"] = (
            "Planning used grasp-time depth geometry propagated with the current gripper pose; "
            "current depth did not provide a usable associated cluster. "
            "This is a holding estimate, not fresh observation or secure-grasp confirmation."
        )
    if reason:
        public["reason"] = reason
    return [TextContent(type="text", text=json.dumps(public, ensure_ascii=False)), *images], dict(
        planner_feedback=public,
        before_return_images=records.get("before_return", []),
        final_images=records[final_label],
        observation_error=observation_error,
        image_errors=image_errors,
    )
