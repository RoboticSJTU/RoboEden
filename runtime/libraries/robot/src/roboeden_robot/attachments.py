"""Bounded CUDA sphere cover of an observed convex volume; private robot adapter."""
from importlib.resources import files
import math
from pathlib import Path
from numbers import Real
import tomllib

import numpy as np


def _options(voxel_radius, max_spheres, max_protrusion, max_uncovered_gap, point_radius, config_path):
    from roboeden_pointcloud import get_voxel_radius
    source = Path(config_path) if config_path is not None else files('roboeden_robot').joinpath('package_config.toml')
    config = tomllib.loads(source.read_text(encoding='utf-8'))
    if type(config.get('schema_version')) is not int or config['schema_version'] != 1:
        raise ValueError('Unsupported packages config schema_version; expected 1')
    if max_spheres is None:
        try:
            max_spheres = config['robot']['attachment']['max_spheres']
        except (KeyError, TypeError) as error:
            raise ValueError('Missing robot.attachment.max_spheres in packages config') from error
    if type(max_spheres) is not int or not 1 <= max_spheres <= 65536:
        raise ValueError('max_spheres must be an integer in [1, 65536]')
    if max_protrusion is None:
        try:
            max_protrusion = config['robot']['attachment']['max_protrusion_m']
        except (KeyError, TypeError) as error:
            raise ValueError('Missing robot.attachment.max_protrusion_m in packages config') from error
    if (isinstance(max_protrusion, (bool, np.bool_)) or not isinstance(max_protrusion, Real)
            or not math.isfinite(max_protrusion) or max_protrusion < 0):
        raise ValueError('max_protrusion must be finite and nonnegative, in metres')
    if max_uncovered_gap is None:
        try:
            max_uncovered_gap = config['robot']['attachment']['max_uncovered_gap_m']
        except (KeyError, TypeError) as error:
            raise ValueError('Missing robot.attachment.max_uncovered_gap_m in packages config') from error
    if (isinstance(max_uncovered_gap, (bool, np.bool_)) or not isinstance(max_uncovered_gap, Real)
            or not math.isfinite(max_uncovered_gap) or max_uncovered_gap <= 0):
        raise ValueError('max_uncovered_gap must be finite and positive, in metres')
    radius = get_voxel_radius(source) if voxel_radius is None else voxel_radius
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, Real) or not math.isfinite(radius) or radius <= 0:
        raise ValueError('voxel_radius must be finite and positive, in metres')
    radius = float(radius)
    from .motion_planning.config import get_point_radius
    point_radius = get_point_radius(source) if point_radius is None else point_radius
    if (isinstance(point_radius, (bool, np.bool_)) or not isinstance(point_radius, Real)
            or not math.isfinite(point_radius) or point_radius < 0):
        raise ValueError('point_radius must be finite and nonnegative, in metres')
    return radius, max_spheres, float(max_protrusion), float(max_uncovered_gap), float(point_radius)


def _grid(extent, radius, budget):
    """Fit cells to the AABB, increasing spacing only when the budget requires it."""
    step = 2 * radius / math.sqrt(3)
    # Bound individual counts before multiplication, even for a tiny requested radius.
    step = max(step, float(max(extent)) / budget)
    def counts(size):
        return [max(1, math.ceil(float(length) / size)) for length in extent]
    count = counts(step)
    if math.prod(count) > budget:
        lo, hi = step, float(max(extent))
        for _ in range(40):
            mid = (lo + hi) / 2
            if math.prod(counts(mid)) > budget:
                lo = mid
            else:
                hi = mid
        count = counts(hi)
    steps = np.asarray(extent) / count
    return count, steps


def _compact(local, flat, centers, radii, keep, occupied, margin, guard, torch):
    """CUDA coverage certificates with packed CPU set-cover reduction.

    One ball must cover each occupied cell's full sample bound after expansion
    by the allowed gap. Dense candidate balls are also covered to retain the filled
    volume approximation, rather than optimizing only the visible surface.
    """
    candidates, sizes = centers[keep], radii[keep]
    if len(candidates) == 1 or margin <= 2 * guard:
        return candidates, sizes
    offsets = torch.linalg.vector_norm(local - centers[flat], dim=1)
    spread = centers.new_zeros(len(centers))
    spread.scatter_reduce_(0, flat, offsets, reduce='amax', include_self=True)
    witnesses = torch.cat((centers[occupied], candidates))
    bounds = torch.cat((spread[occupied], sizes))
    # Bound GPU workspace, then store the combinatorial problem as packed CPU
    # bitsets. Integer bit operations avoid a GPU synchronization per swap.
    chunk = max(8, (4_000_000 // len(candidates) // 8) * 8)
    if len(candidates)*len(witnesses) <= 16_000_000:
        from .cover import solve, _load
        if _load() is not None:
            matrix = np.empty((len(witnesses), len(candidates)), dtype=np.bool_)
            for start in range(0, len(witnesses), chunk):
                distances = torch.cdist(witnesses[start:start + chunk], candidates)
                covered = (distances + bounds[start:start + chunk, None]
                           < sizes[None] + margin - 2 * guard)
                matrix[start:start + chunk] = covered.cpu().numpy()
            cpu = sizes.cpu().numpy()
            selected = solve(matrix, np.argsort(-cpu, kind='stable'), cpu)
            if selected is not None:
                return candidates[selected], sizes[selected]
    packed, inverse = [], []
    sizes_cpu = sizes.cpu().numpy()
    radius_order = np.argsort(-sizes_cpu, kind='stable').tolist()
    for start in range(0, len(witnesses), chunk):
        distances = torch.cdist(witnesses[start:start + chunk], candidates)
        cover = (distances + bounds[start:start + chunk, None]
                 < sizes[None] + margin - 2 * guard)
        host = cover.cpu().numpy()
        packed.append(np.packbits(host, axis=0, bitorder='little'))
        inverse.extend(int.from_bytes(row.tobytes(), 'little') for row in
                       np.packbits(host[:, radius_order], axis=1, bitorder='little'))
    packed = np.concatenate(packed, axis=0)
    masks = [int.from_bytes(column.tobytes(), 'little') for column in packed.T]
    all_rows = (1 << len(witnesses)) - 1
    combined = 0
    for mask in masks:
        combined |= mask
    if combined != all_rows:
        # A cell's ball bound can be stricter than coverage by several balls.
        # The dense model has already passed the exact point-gap check.
        return candidates, sizes

    def union(indices):
        covered = 0
        for index in indices:
            covered |= masks[index]
        return covered

    def greedy(first):
        remaining, selected = all_rows, []
        while remaining:
            choice = first if not selected else max(
                range(len(masks)), key=lambda i: (masks[i] & remaining).bit_count())
            selected.append(choice)
            remaining &= ~masks[choice]
        return selected

    def prune(indices):
        result = list(indices)
        for index in reversed(indices):
            others = [i for i in result if i != index]
            if union(others) == all_rows:
                result = others
        return result

    def improve(indices):
        selected = prune(indices)
        changed = True
        while changed and len(selected) > 2:
            changed = False
            prefix, suffix = [0], [0] * (len(selected) + 1)
            for index in selected:
                prefix.append(prefix[-1] | masks[index])
            for k in reversed(range(len(selected))):
                suffix[k] = suffix[k + 1] | masks[selected[k]]
            for a in range(len(selected) - 1):
                middle = 0
                for b in range(a + 1, len(selected)):
                    needed = all_rows & ~(prefix[a] | middle | suffix[b + 1])
                    middle |= masks[selected[b]]
                    # Intersect inverse witness bitsets instead of scanning
                    # every candidate for each pair. Radius order is unchanged.
                    choices = (1 << len(masks)) - 1
                    while needed and choices:
                        row = needed & -needed
                        choices &= inverse[row.bit_length() - 1]
                        needed ^= row
                    replacement = radius_order[(choices & -choices).bit_length() - 1] if choices else None
                    if replacement is not None:
                        others = [index for k, index in enumerate(selected) if k not in (a, b)]
                        selected = prune(list(dict.fromkeys(others + [replacement])))
                        changed = True
                        break
                if changed:
                    break
        return selected

    best_gain = max(range(len(masks)), key=lambda i: masks[i].bit_count())
    seeds = list(dict.fromkeys([best_gain, radius_order[0]]))
    solutions = [improve(greedy(first)) for first in seeds]
    selected = min(solutions, key=lambda indices: (len(indices), -float(sizes_cpu[indices].sum())))
    return candidates[selected], sizes[selected]


def from_mask(mask, frame, T_root_camera, T_root_eef, *, voxel_radius, max_spheres,
              max_protrusion, max_uncovered_gap, point_radius, filter_extra_margin, config_path):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Attachment construction requires CUDA; CPU fallback is disabled')
    with torch.no_grad():
        depth = torch.tensor(frame.depth.copy(), device='cuda:0', dtype=torch.float64)
        valid = torch.tensor(np.array(mask, copy=True), device='cuda:0') & torch.isfinite(depth) & (depth > 0)
        y, x = torch.where(valid)
        if not len(x):
            raise ValueError('mask contains no valid positive finite depth pixels')
        K = torch.tensor(frame.K.copy(), device='cuda:0', dtype=torch.float64)
        pixels = torch.stack((x.to(torch.float64) + frame.pixel_center_offset,
                              y.to(torch.float64) + frame.pixel_center_offset,
                              torch.ones_like(x, dtype=torch.float64)), dim=1)
        rays = pixels @ torch.linalg.inv(K).T
        points = rays * (depth[valid] / rays[:, 2])[:, None]
        T = torch.tensor(T_root_camera, device='cuda:0', dtype=torch.float64)
        points = points @ T[:3, :3].T + T[:3, 3]
    return _from_points(points, T_root_eef, voxel_radius=voxel_radius, max_spheres=max_spheres,
        max_protrusion=max_protrusion, max_uncovered_gap=max_uncovered_gap, point_radius=point_radius,
        filter_extra_margin=filter_extra_margin, config_path=config_path)


def from_points(points, T_root_eef, *, voxel_radius, max_spheres, max_protrusion,
                max_uncovered_gap, point_radius, filter_extra_margin, config_path):
    """Fit the same bounded envelope to an already body-filtered root-frame cloud."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError('points must be nonempty finite (N,3) in robot root coordinates')
    return _from_points(p, T_root_eef, voxel_radius=voxel_radius, max_spheres=max_spheres,
        max_protrusion=max_protrusion, max_uncovered_gap=max_uncovered_gap, point_radius=point_radius,
        filter_extra_margin=filter_extra_margin, config_path=config_path)


def _from_points(points, T_root_eef, *, voxel_radius, max_spheres, max_protrusion,
                 max_uncovered_gap, point_radius, filter_extra_margin, config_path):
    radius, budget, protrusion, max_gap, point_radius = _options(
        voxel_radius, max_spheres, max_protrusion, max_uncovered_gap, point_radius, config_path)
    gap_limit = min(max_gap, point_radius + filter_extra_margin)
    import torch
    from scipy.spatial import ConvexHull, QhullError
    if not torch.cuda.is_available():
        raise RuntimeError('Attachment construction requires CUDA; CPU fallback is disabled')
    with torch.no_grad():
        points = torch.as_tensor(points, device='cuda:0', dtype=torch.float64)
        if not torch.isfinite(points).all():
            raise ValueError('Backprojected object points must be finite')
        if torch.any(points.abs() > np.finfo(np.float32).max):
            raise ValueError('Object points must be representable as float32')
        lower, upper = points.amin(0), points.amax(0)
        center = (lower + upper) / 2
        local = points - center
        basis = torch.eye(3, device='cuda:0', dtype=torch.float64)
        # A 3x3 CUDA PCA avoids wasting the sphere budget on a tilted thin face
        # or elongated body. Only accept a materially tighter bounding volume.
        centered = local - local.mean(0)
        _, candidate = torch.linalg.eigh(centered.T @ centered / len(centered))
        aligned = local @ candidate
        aligned_lower, aligned_upper = aligned.amin(0), aligned.amax(0)
        if torch.prod(aligned_upper - aligned_lower) < .8 * torch.prod(upper - lower):
            offset = (aligned_lower + aligned_upper) / 2
            basis = candidate
            # Eigenvector signs may produce a reflection; retain a right-handed frame.
            if torch.linalg.det(basis) < 0:
                basis = basis.clone(); basis[:, 0] *= -1
                aligned = local @ basis
                aligned_lower, aligned_upper = aligned.amin(0), aligned.amax(0)
                offset = (aligned_lower + aligned_upper) / 2
            center = center + basis @ offset
            local = aligned - offset
            lower, upper = aligned_lower - offset, aligned_upper - offset
        extent = (upper - lower).cpu().numpy()
        if not np.isfinite(extent).all():
            raise ValueError('Object extent must be finite')
        count, steps = _grid(extent, radius, budget)
        steps_gpu = torch.tensor(steps, device='cuda:0', dtype=torch.float64)
        lower = -(upper - lower) / 2
        counts_gpu = torch.tensor(count, device='cuda:0', dtype=torch.int64)
        indices = torch.cartesian_prod(*(torch.arange(n, device='cuda:0') for n in count))
        centers = lower + (indices + .5) * steps_gpu
        safe_steps = torch.where(steps_gpu > 0, steps_gpu, 1.)
        cells = torch.floor((local - lower) / safe_steps).to(torch.int64)
        cells = torch.minimum(cells.clamp_min(0), counts_gpu - 1)
        flat = (cells[:, 0] * count[1] + cells[:, 1]) * count[2] + cells[:, 2]
        samples = torch.bincount(flat, minlength=len(centers))
        sums = torch.zeros_like(centers)
        sums.index_add_(0, flat, local)
        occupied = samples > 0
        # A measured cell's mean lies inside the true observed convex hull.
        # A hull built from these <=budget means cannot expand that hull.
        centers[occupied] = sums[occupied] / samples[occupied, None]
        try:
            equations = ConvexHull(centers[occupied].cpu().numpy()).equations
        except QhullError:
            equations = None
        clearance = centers.new_zeros(len(centers))
        keep = occupied.clone()
        if equations is not None:
            planes = torch.tensor(equations, device='cuda:0', dtype=torch.float64)
            chunk = max(1, 1_000_000 // len(planes))
            for start in range(0, len(centers), chunk):
                block = centers[start:start + chunk]
                clearance[start:start + chunk] = -(block @ planes[:, :3].T + planes[:, 3]).amax(1)
            keep |= clearance > 0
        # B(c, clearance(c)) is inside the hull. Increasing its radius by p
        # protrudes at most p in Euclidean distance, also at hull corners.
        # Reserve roundoff room before exporting float32 centers and poses.
        guard = 1e-6
        radii = clearance.clamp_min(0) + protrusion - guard
        keep &= radii > 0
        if not keep.any():
            raise ValueError('No positive-radius sphere satisfies max_protrusion; provide a nondegenerate volume or a larger protrusion allowance')
        sphere_centers = centers[keep]
        sphere_radii = radii[keep]
        # The owning cell gives an O(N) upper bound on distance to the sphere
        # union. Refine only points whose bound cannot establish the constraint.
        own_gap = torch.linalg.vector_norm(local - centers[flat], dim=1) - radii[flat]
        own_gap = torch.where(keep[flat], own_gap, float('inf'))
        uncertain = local[own_gap + guard >= gap_limit]
        if len(uncertain):
            chunk = max(1, 4_000_000 // len(sphere_centers))
            for start in range(0, len(uncertain), chunk):
                distances = torch.cdist(uncertain[start:start + chunk], sphere_centers) - sphere_radii
                if torch.any(distances.amin(1) + guard >= gap_limit):
                    raise ValueError('Attachment fit cannot meet the inward/self-filter gap bound within max_spheres; increase the sphere budget or use better depth observations')
        sphere_centers, sphere_radii = _compact(
            local, flat, centers, radii, keep, occupied, gap_limit, guard, torch)
        # Check all original samples against the exported subset, independent
        # of the cell certificates and of the greedy selection heuristic.
        chunk = max(1, 4_000_000 // len(sphere_centers))
        for start in range(0, len(local), chunk):
            gaps = (torch.cdist(local[start:start + chunk], sphere_centers) - sphere_radii).amin(1)
            if torch.any(gaps + guard >= gap_limit):
                raise ValueError('Compacted attachment does not satisfy the inward/self-filter gap bound')
        balls = torch.cat((sphere_centers, sphere_radii[:, None]), dim=1).to(torch.float32)
        center = center.cpu().numpy()
        if not torch.isfinite(balls).all() or not np.isfinite(center.astype(np.float32)).all():
            raise ValueError('Object geometry must be representable as float32')
        T_root_object = np.eye(4)
        T_root_object[:3, :3] = basis.cpu().numpy()
        T_root_object[:3, 3] = center
        T_eef_object = np.linalg.inv(T_root_eef.astype(np.float64)) @ T_root_object
        return {'spheres': balls.cpu().numpy().copy(), 'T_eef_object': T_eef_object.astype(np.float32)}



def merge_attachments(parts):
    """Union spheres into EEF frame without thinning or changing radii.

    Caller establishes all parts represent the same object's same capture state.
    Native attachment schema remains exactly spheres and T_eef_object.
    """
    from .cameras import rigid
    balls=[]
    for part in parts:
        sphere=np.asarray(part['spheres'],float)
        transform=rigid(part['T_eef_object'],'T_eef_object')
        if sphere.ndim!=2 or sphere.shape[1]!=4 or not len(sphere) or not np.isfinite(sphere).all() or np.any(sphere[:,3]<=0):
            raise ValueError('Attachment spheres must be finite nonempty (N,4), positive radii')
        posed=sphere.copy();posed[:,:3]=sphere[:,:3] @ transform[:3,:3].T + transform[:3,3]
        balls.append(posed)
    if not balls:raise ValueError('At least one attachment is required')
    return {'spheres':np.concatenate(balls),'T_eef_object':np.eye(4)}
