"""Recover a supported object's planar footprint and a reference face from RGB-D."""

import numpy as np

from roboeden_action_tools.box_perception import box_masks, box_points
from roboeden_action_tools.perception import mask_world_points


def _hint_points(snapshot, scene_points, hints):
    boxes = {hint.camera_id: hint.bbox_xyxy for hint in hints}
    masks = box_masks(snapshot, boxes, camera_ids=tuple(boxes))
    world_parts = []
    for name in boxes:
        mask = masks[name]
        # Regular subsampling preserves both ends of a broad reference face.
        sampled = np.zeros_like(mask)
        sampled[::4, ::4] = mask[::4, ::4]
        _, points = mask_world_points(snapshot.images[name], sampled)
        if len(points):
            world_parts.append(points)
    if world_parts:
        world = np.concatenate(world_parts)
        if len(world) >= 12:
            transform = snapshot.T_world_root
            return (world - transform[:3, 3]) @ transform[:3, :3]
    rows, _ = box_points(snapshot, scene_points, boxes)
    if len(rows) < 12:
        raise ValueError("insufficient_reference_or_destination_depth")
    return scene_points[rows]


def _face_axis(points, up):
    # Estimate the dominant vertical face in a box that can include its border.
    sample = points[::max(1, len(points) // 2500)]
    rng = np.random.default_rng(42)
    triples = sample[rng.integers(len(sample), size=(64, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-5
    normals[valid] /= lengths[valid, None]
    valid &= np.abs(normals @ up) < .5
    if not np.any(valid):
        raise ValueError("reference_needs_visible_upright_face")
    normals, origins = normals[valid], triples[valid, 0]
    distances = abs(sample @ normals.T - np.einsum("ij,ij->i", origins, normals))
    inliers = distances <= .006
    mask = inliers[:, inliers.sum(axis=0).argmax()]
    if mask.sum() < max(8, .35 * len(sample)):
        raise ValueError("reference_face_ambiguous")
    _, _, axes = np.linalg.svd(sample[mask] - sample[mask].mean(axis=0), full_matrices=False)
    axis = np.cross(up, axes[-1])
    return axis / np.linalg.norm(axis)


def slide_geometry(snapshot, scene_points, object_points, reference_hints, destination_hints):
    """Return root-frame footprint, coplanar destination, and shortest parallel rotation.

    Reference hints cover an upright face whose horizontal span defines alignment.
    Destination hints cover a clear tabletop patch centered at the desired site.
    """
    if len(object_points) < 12:
        raise ValueError("insufficient_sliding_object_depth")
    up = snapshot.T_world_root[:3, :3].T @ np.array([0., 0., 1.])
    flat = object_points - (object_points @ up)[:, None] * up
    _, singular, axes = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    if singular[0] < 1.25 * singular[1] or singular[1] < 1e-5:
        raise ValueError("sliding_object_has_ambiguous_long_axis")
    long_axis = axes[0]
    short_axis = np.cross(up, long_axis)
    basis = np.stack((long_axis, short_axis, up))
    low, high = np.quantile(object_points @ basis.T, [.005, .995], axis=0)
    reference = _face_axis(_hint_points(snapshot, scene_points, reference_hints), up)
    if long_axis @ reference < 0:
        reference = -reference
    yaw = np.arctan2(up @ np.cross(long_axis, reference), long_axis @ reference)
    destination = _hint_points(snapshot, scene_points, destination_hints)
    height = destination @ up
    support_height = np.median(height)
    surface = destination[abs(height - support_height) < .005]
    if len(surface) < max(8, .5 * len(destination)):
        raise ValueError("destination_needs_clear_horizontal_patch")
    # Sliding preserves contact with the support even when the base is hidden.
    bottom = min(low[2], support_height) if abs(low[2] - support_height) < .045 else low[2]
    low[2] = bottom
    center = ((low + high) / 2) @ basis
    target = np.median(surface, axis=0)
    target += (center @ up - target @ up) * up
    return dict(center=center, target_center=target, long_axis=long_axis,
                short_axis=short_axis, yaw=float(yaw), up=up,
                half_length=float((high[0] - low[0]) / 2),
                half_width=float((high[1] - low[1]) / 2),
                bottom=float(bottom), top=float(high[2]))
