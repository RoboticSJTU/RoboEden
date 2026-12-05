"""Rank grasp candidates by score and approach direction."""

import numpy as np


def prefer_downward_grasps(eligible, root_grasps, world_from_root, scores, *, orientation_weight=1.0):
    """Rank by score + weight*cos(world-down angle), with stable ties.

    Return original indices and all angles in degrees; do not filter the pool."""
    weight = np.asarray(orientation_weight)
    if weight.ndim != 0 or weight.dtype.kind not in "iuf" or not np.isfinite(weight) or weight < 0:
        raise ValueError("orientation_weight must be a finite nonnegative real scalar")
    scores = np.asarray(scores)
    if scores.shape != (len(root_grasps),) or not np.isfinite(scores).all():
        raise ValueError("scores must be finite with shape (N,)")
    world_axes = np.asarray(world_from_root)[:3, :3] @ root_grasps[:, :3, 2].T
    alignment = np.clip(-world_axes[2], -1.0, 1.0)
    angles = np.rad2deg(np.arccos(alignment))
    ids = np.asarray(eligible, dtype=int)
    order = np.argsort(-(scores[ids] + float(weight) * alignment[ids]), kind="stable")
    return ids[order].tolist(), angles
