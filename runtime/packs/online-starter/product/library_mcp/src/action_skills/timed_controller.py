"""Adapt the pre-submit boundary without changing the protected controller or return."""

from functools import wraps
import base64
import json

from mcp.types import ImageContent, TextContent
from roboeden_runtime.observation import png_bytes
from .deadline import PlanningTimeout, REASON


def instrument(controller, permit):
    phase = controller.set_phase
    def set_phase(name):
        phase(name)
        if name == "trajectory_execution":
            # This is the last hook before the controller calls its bridge
            # client. Only the MCP parent can authorize the first submission.
            permit().submit()
    controller.set_phase = set_phase

    run = controller.run
    def guarded(action, request, function, **kwargs):
        @wraps(function)
        def execute(owner, values):
            try:
                permit().check()
                result = function(owner, values)
                permit().check()
                return result
            except PlanningTimeout:
                return dict(status="not_executed", reason="planning_timeout")
        return run(action, request, execute, **kwargs)
    controller.run = guarded
    return controller


class CurrentViews(list):
    """Private observation identity; the public MCP response remains a plain block list."""


def timeout_views(controller):
    observation_id, obs, _ = controller._read_observation()
    cameras = {cam.name: cam for cam in obs.images}
    names = controller.robot_camera_names
    if not names or set(cameras) != set(names):
        raise RuntimeError("Cannot prepare deadline feedback without every configured robot camera")
    def text(msg):
        return TextContent(type="text", text=msg)
    reply = [text(json.dumps({"status": "not_executed", "reason": REASON})), text("Observation: final")]
    for name in names:
        data = base64.b64encode(png_bytes(cameras[name].rgb)).decode()
        reply.extend([text("Camera: " + name), ImageContent(type="image", mimeType="image/png", data=data)])
    blocks = CurrentViews(reply)
    blocks.observation_id, blocks.camera_names = observation_id, tuple(names)
    return blocks

def record_wait_timeout(controller, name, arguments, views):
    """Even a request expiring in the queue has a distinct known zero-motion receipt."""
    from roboeden_runtime.action_log import ActionLog

    log = ActionLog(controller.log_directory, name, arguments)
    log.phase("pre_submit_wait")
    images = []
    for index, (camera, block) in enumerate(zip(views.camera_names, views[3::2])):
        filename = f"final_camera_{index}.png"
        log.write(lambda: (log.directory / filename).write_bytes(base64.b64decode(block.data)))
        images.append(dict(camera_id=camera, file=filename))
    log.finish(dict(status="not_executed", reason="planning_timeout", phase="pre_submit_wait",
                    execution=None, executions=[], action_steps=0, released=False, command_outcome_unknown=False,
                    input_observation_id=views.observation_id, final_observation_id=views.observation_id,
                    return_boundary=dict(policy=getattr(controller,"automatic_return_policy","after_each_manipulation"), triggered=False,
                                         process_boundary=False),
                    planner_feedback=json.loads(views[0].text), final_images=images, before_return_images=[],
                    observation_error=None, image_errors=[]))
