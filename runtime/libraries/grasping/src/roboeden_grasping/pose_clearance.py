"""CUDA batch translation out of local point/sphere collision intervals."""

import numpy as np


def lift_poses(
    poses,
    spheres,
    points,
    up,
    point_radius,
    clearance,
    max_lift,
    *,
    pose_chunk,
    point_chunk,
    max_iterations,
    epsilon,
):
    """Return copies, upward distances and a validity mask; never move downward.

    Each point/sphere pair excludes one interval on the translation axis. Jump
    over intervals containing the current distance, simultaneously for a batch
    of poses. Disjoint intervals above a clear pose do not cause a jump. This is
    an endpoint adjustment, not validation of approach or closing motion.
    """
    import torch

    result = np.asarray(poses, dtype=np.float32).copy()
    distances = np.zeros(len(result), dtype=np.float32)
    passed = np.ones(len(result), dtype=bool)
    if not len(result) or not len(points):
        return result, distances, passed
    device = "cuda:0"
    direction = torch.as_tensor(up, dtype=torch.float32, device=device)
    # Orthonormal coordinates keep squared distances accurate near small balls.
    axis = torch.eye(3, device=device)[torch.argmin(direction.abs())]
    x = torch.nn.functional.normalize(torch.cross(direction, axis, dim=0), dim=0)
    basis = torch.stack([x, torch.cross(direction, x, dim=0), direction], dim=1)
    cloud = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=device)
    origin = cloud.mean(0)
    cloud = (cloud - origin) @ basis
    balls = torch.as_tensor(spheres, dtype=torch.float32, device=device)
    radius = balls[:, 3] + point_radius + clearance
    with torch.inference_mode():
        from .geometry_cuda import lift, _bounded

        if (
            _bounded(np.asarray(points), (3,))
            and _bounded(np.asarray(spheres), (4,))
            and np.isfinite(up).all()
            and np.max(np.abs(up)) <= 2
        ):
            fast = lift(
                torch,
                result,
                balls,
                radius,
                origin,
                basis,
                cloud,
                pose_chunk,
                max_iterations,
                max_lift,
                epsilon,
            )
            if fast is not None:
                distances[:] = fast[0]
                passed[:] = fast[1]
                result[:, :3, 3] += distances[:, None] * np.asarray(up, dtype=np.float32)
                return result, distances, passed
        for first in range(0, len(result), pose_chunk):
            T = torch.as_tensor(result[first : first + pose_chunk], device=device)
            centers = (
                balls[None, :, :3] @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3] - origin
            ) @ basis
            # Only the vertical tubes swept by this batch can affect its lift.
            low = (centers[..., :2] - radius[None, :, None]).amin((0, 1))
            high = (centers[..., :2] + radius[None, :, None]).amax((0, 1))
            nearby = cloud[((cloud[:, :2] >= low) & (cloud[:, :2] <= high)).all(1)]
            lanes, lower, upper = [], [], []
            for begin in range(0, len(nearby), point_chunk):
                p = nearby[begin : begin + point_chunk]
                squared = ((centers[:, :, None, :2] - p[None, None, :, :2]) ** 2).sum(-1)
                remaining = radius[None, :, None] ** 2 - squared
                b, s, j = torch.where(remaining >= 0)
                half = remaining[b, s, j].clamp_min(0).sqrt()
                height = p[j, 2] - centers[b, s, 2]
                lo, hi = height - half, height + half
                keep = (hi >= 0) & (lo <= max_lift)
                lanes.append(b[keep])
                lower.append(lo[keep])
                upper.append(hi[keep])
            if not lanes:
                continue
            lane, lo, hi = torch.cat(lanes), torch.cat(lower), torch.cat(upper)
            shift = torch.zeros(len(T), device=device)
            valid = torch.ones(len(T), dtype=torch.bool, device=device)
            # Bounds work for adversarial chains without treating exhaustion as
            # success. Common surfaces settle in a handful of parallel jumps.
            for _ in range(max_iterations):
                hit = valid[lane] & (lo <= shift[lane]) & (hi >= shift[lane])
                ends = torch.where(hit, hi + epsilon, 0.0)
                next_shift = torch.zeros_like(shift).scatter_reduce_(0, lane, ends, reduce="amax")
                moving = next_shift > shift
                if not bool(moving.any()):
                    break
                valid &= next_shift <= max_lift
                shift = torch.maximum(shift, next_shift.clamp_max(max_lift))
            else:
                hit = valid[lane] & (lo <= shift[lane]) & (hi >= shift[lane])
                unresolved = torch.zeros(len(T), device=device).scatter_reduce_(
                    0, lane, hit.float(), reduce="amax"
                )
                valid &= unresolved == 0
            distances[first : first + len(T)] = shift.cpu().numpy()
            passed[first : first + len(T)] = valid.cpu().numpy()
    result[:, :3, 3] += distances[:, None] * np.asarray(up, dtype=np.float32)
    return result, distances, passed
