"""Shared final gates for geometry proposals and externally supplied poses."""

import numpy as np
from scipy.spatial import cKDTree

from .collision import SphereEnvironment


def distinct_indices(poses, scores, accepted=None, limit=None):
    """Stable score order, suppressing poses within 3 mm AND 5 degrees."""
    indices = np.arange(len(poses)) if accepted is None else np.flatnonzero(accepted)
    ranked = indices[np.argsort(-scores[indices], kind="stable")]
    chosen = []
    for index in ranked:
        if chosen:
            others = poses[chosen]
            distance = np.linalg.norm(others[:, :3, 3] - poses[index, :3, 3], axis=1)
            cosine = (np.einsum("bij,ij->b", others[:, :3, :3], poses[index, :3, :3]) - 1) / 2
            if np.any((distance < 0.003) & (cosine > np.cos(np.deg2rad(5)))):
                continue
        chosen.append(int(index))
        if len(chosen) == limit:
            break
    return chosen


def _check_steps(generator, points, radius, balls):
    """All sampled steps must pass for a pose to survive."""
    count, steps, spheres, _ = balls.shape
    with SphereEnvironment(generator.library, points, generator.geometry.spheres[:, 3], radius) as env:
        if not isinstance(balls, np.ndarray):
            return env._check_steps(balls)
        free = env.check(balls.reshape(count * steps, spheres, 4))
    return free.reshape(count, steps).all(axis=1)


def screen_closure(generator, poses, widths, accepted, *, observed, target, scene):
    """Update accepted in place and return the count before the background gate.

    The observed surface permits contact with the pads. The padded background
    checks every sphere, excluding only matching target planning points.
    """
    ids = np.flatnonzero(accepted)
    if not len(ids):
        return 0
    model = generator.geometry
    if poses.dtype == np.float32 and hasattr(model.planning, "_sphere_batch"):
        closing = model._closing_tensor(poses[ids], widths[ids])
    else:
        closing = model.closing_sets(poses[ids], widths[ids])
    passed = _check_steps(
        generator, observed, 0.0, closing[:, :, np.flatnonzero(~model.contact_spheres)]
    )
    accepted[ids] = passed
    survivors = ids[passed]
    if scene is not None and len(survivors):
        background = scene[cKDTree(target).query(scene, workers=1)[0] > 1e-6]
        if len(background):
            accepted[survivors] = _check_steps(
                generator, background, generator.point_radius, closing[np.flatnonzero(passed)]
            )
    return len(survivors)
