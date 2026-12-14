"""Public RGB-D mask association and camera hint reprojection."""

from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree

from ._pointcloud import project_mask as _project_mask


def mask_world_points(frame, mask):
    """Return valid-depth pixel indices and their world-frame points."""
    v, u = np.nonzero(mask & np.isfinite(frame.depth) & (frame.depth > 0))
    pixels = np.column_stack(
        (u + frame.pixel_center_offset, v + frame.pixel_center_offset, np.ones(len(u)))
    )
    points = (pixels @ np.linalg.inv(frame.K).T) * frame.depth[v, u, None]
    return (v, u), points @ frame.T_world_camera[:3, :3].T + frame.T_world_camera[:3, 3]


def mask_in_hint(frame, mask, hint_frame, box):
    """Select current depth points using a source RGB box; its depth is not needed."""
    if _project_mask is not None:
        result = _project_mask(frame, mask, hint_frame, box)
        if result is not None:
            return result
    pixels, world = mask_world_points(frame, mask)
    points = (world - hint_frame.T_world_camera[:3, 3]) @ hint_frame.T_world_camera[:3, :3]
    visible = points[:, 2] > 0
    uv = points @ hint_frame.K.T
    uv = uv[:, :2] / np.where(visible, uv[:, 2], 1)[:, None]
    h, w = hint_frame.depth.shape
    low, high = np.asarray(box[:2]) * [w, h], np.asarray(box[2:]) * [w, h]
    keep = visible & np.all((uv >= low) & (uv <= high), axis=1)
    result = np.zeros_like(mask)
    result[pixels[0][keep], pixels[1][keep]] = True
    return result


def associate_target_masks(images, masks, anchor, *, distance_m=0.02):
    """Keep other views' depth samples near the selected target surface."""
    _, reference = mask_world_points(images[anchor], masks[anchor])
    tree = cKDTree(reference)
    associated = dict(masks)
    for name, mask in masks.items():
        if name == anchor:
            continue
        pixels, points = mask_world_points(images[name], mask)
        keep = tree.query(points)[0] <= distance_m
        selected = np.zeros_like(mask)
        selected[pixels[0][keep], pixels[1][keep]] = True
        associated[name] = selected
    return associated


def masked_object_points(body_cloud, snapshot, masks, *, depth_tolerance=0.012, return_indices=False):
    """Associate body-filtered fused rows with current, depth-consistent masks.

    Projection checks optical depth to avoid labeling a background point through
    an occluding foreground mask.
    """
    selected = np.zeros(len(body_cloud), bool)
    for name, mask in masks.items():
        frame = snapshot.images[name]
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != frame.depth.shape:
            raise ValueError("Object masks must be aligned boolean images")
        T = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
        points = body_cloud @ T[:3, :3].T + T[:3, 3]
        visible = points[:, 2] > 0
        indices = np.flatnonzero(visible)
        projected = points[indices] @ frame.K.T
        pixels = np.rint(
            projected[:, :2] / projected[:, 2, None] - frame.pixel_center_offset
        ).astype(int)
        h, w = mask.shape
        inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
        indices, pixels = indices[inside], pixels[inside]
        u, v = pixels.T
        keep = (
            mask[v, u]
            & (frame.depth[v, u] > 0)
            & (abs(frame.depth[v, u] - points[indices, 2]) <= depth_tolerance)
        )
        selected[indices[keep]] = True
    return np.flatnonzero(selected) if return_indices else body_cloud[selected]


def capture_views(robot, observation):
    """Capture all configured robot cameras without modifying their depth images."""
    parameters = robot.get_parameters()
    available = {image.name: image for image in observation.images}
    selected = [name for name in available if name in parameters["cameras"]]
    if not selected:
        raise ValueError("No configured robot RGB-D camera is available")
    images = [available[name] for name in selected]
    return robot.capture_context(
        replace(observation, images=images), observation_id=observation.extras["observation_id"]
    )
