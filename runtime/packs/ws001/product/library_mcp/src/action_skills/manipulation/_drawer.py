"""Select a planner for one drawer action and retry disconnected local grasps."""
import numpy as np

from roboeden_action_tools.perception import mask_in_hint
from roboeden_robot.motion_planning.drawer import for_robot


def plan_drawer(controller, request, plan, disconnected_reason):
    robot = controller.robot
    fast = for_robot(robot)
    snapshot = controller.capture_views()
    if fast is None:
        return plan(controller, request, snapshot, controller.environment(snapshot), robot.motion_planning)

    environment = fast.environment(snapshot, controller.config_path)
    result = plan(controller, request, snapshot, environment, fast)
    # Only this planning rejection precedes any command dispatch.
    if (fast.used_local_contact and result.get('status') == 'not_executed'
            and result.get('reason') == disconnected_reason):
        fast.use_local_contact = False
        return plan(controller, request, snapshot, environment, fast)
    return result


def box_rows(snapshot, cloud, hints):
    """Project fused rows first, then test only their visible pixels against the hints."""
    if not hints or not set(hints).issubset(snapshot.images):
        raise ValueError("At least one available hint camera is required")
    for x0, y0, x1, y1 in hints.values():
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Expected a normalized nonempty xyxy box")
    selected = np.zeros(len(cloud), bool)
    for frame in snapshot.images.values():
        transform = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
        points = cloud @ transform[:3, :3].T + transform[:3, 3]
        rows = np.flatnonzero(points[:, 2] > 0)
        uv = points[rows] @ frame.K.T
        u, v = np.rint(uv[:, :2] / uv[:, 2:] - frame.pixel_center_offset).astype(int).T
        h, w = frame.depth.shape
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        rows, u, v = rows[inside], u[inside], v[inside]
        depth = frame.depth[v, u]
        visible = (depth > 0) & (np.abs(depth - points[rows, 2]) <= .012)
        rows, u, v = rows[visible], u[visible], v[visible]
        mask = np.zeros((h, w), bool)
        mask[v, u] = True
        for camera, box in hints.items():
            mask = mask_in_hint(frame, mask, snapshot.images[camera], box)
        selected[rows[mask[v, u]]] = True
    return np.flatnonzero(selected)
