"""Single-view height-section proposals and shared collision-first ranking."""

import math
import time

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

from .contact_policy import bilateral, shallow_slip_penalty
from ._screening import distinct_indices, screen_closure
from .height_field import height_columns


def section_sides(columns, image, mask, depth_limit):
    """Shallow hypotheses at outer silhouettes AND observed internal height drops.

    Interior depth steps allow a cup rim to be pinched without enclosing the cup.
    Invalid depth, occluders and cropped image boundaries do not establish space.
    """
    if columns is None:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    h = columns["height"]
    spacing = columns["spacing"]
    observed = h[h > 0]
    levels = np.unique(np.maximum(0.002, np.quantile(observed, [0.2, 0.5, 0.8, 1.0]) - depth_limit / 2))
    camera = np.asarray(image.T_world_camera)
    K = np.asarray(image.K)
    depth = np.asarray(image.depth)
    samples = []
    normals = []
    for level in levels:
        occupied = h > level
        boundary = occupied & ~binary_erosion(occupied, structure=np.ones((3, 3)))
        xy = np.argwhere(boundary)
        grad = np.gradient(gaussian_filter(occupied.astype(float), 1.0))
        n = -np.column_stack([g[tuple(xy.T)] for g in grad])
        length = np.linalg.norm(n, axis=1)
        keep = length > 1e-5
        xy, n = xy[keep], n[keep] / length[keep, None]
        z = h[tuple(xy.T)]
        local = np.column_stack([(xy + columns["low"] + 0.5) * spacing, z])
        outside = local.copy()
        outside[:, :2] += n * (3 * spacing)
        world = outside @ columns["basis"].T + columns["origin"]
        pc = (world - camera[:3, 3]) @ camera[:3, :3]
        uv = pc @ K.T
        pixel = np.floor(uv[:, :2] / uv[:, 2:]).astype(int)
        valid = (
            (pixel[:, 0] >= 0)
            & (pixel[:, 0] < depth.shape[1])
            & (pixel[:, 1] >= 0)
            & (pixel[:, 1] < depth.shape[0])
            & (pc[:, 2] > 0)
        )
        ids = np.flatnonzero(valid)
        x, y = pixel[ids].T
        d = depth[y, x]
        known = np.isfinite(d) & (d > 0)
        ids, x, y, d = ids[known], x[known], y[known], d[known]
        if not len(ids):
            continue
        rays = (
            np.c_[x + image.pixel_center_offset, y + image.pixel_center_offset, np.ones(len(x))]
            @ np.linalg.inv(K).T
        )
        outside_world = (rays * (d / rays[:, 2])[:, None]) @ camera[:3, :3].T + camera[:3, 3]
        lower = (outside_world - columns["origin"]) @ columns["basis"][:, 2]
        bottom = np.maximum.reduce([z[ids] - depth_limit, lower + 0.001, np.full(len(ids), 0.001)])
        good = bottom < z[ids] - 0.001
        ids = ids[good]
        bottom = bottom[good]
        if not len(ids):
            continue
        strips = np.repeat(local[ids, None], 5, axis=1)
        strips[:, :, 2] = bottom[:, None] + np.linspace(0, 1, 5) * (z[ids] - bottom)[:, None]
        samples.append(strips.reshape(-1, 3) @ columns["basis"].T + columns["origin"])
        normals.append(np.repeat(np.c_[n[ids], np.zeros(len(ids))] @ columns["basis"].T, 5, axis=0))
    if not samples:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    return np.concatenate(samples).astype(np.float32), np.concatenate(normals).astype(np.float32)


def propose(generator, p, n, plane, scene, rng):
    """Pair 3D contact extrema and sample a full turn about each closing axis."""
    from .generator import _rotations

    torch = generator.torch
    model = generator.geometry
    opt = generator.options
    good = torch.where(n.norm(dim=1) > 0.6)[0].cpu().numpy()
    if len(good) > opt.max_anchors:
        good = rng.choice(good, opt.max_anchors, replace=False)
    if not len(good):
        return np.empty((0, 4, 4), np.float32)
    ids = torch.as_tensor(good, device="cuda:0")
    a = p[ids]
    axis = -torch.nn.functional.normalize(n[ids], dim=1)
    delta = p[None] - a[:, None]
    separation = (delta * axis[:, None]).sum(-1)
    across = delta - separation[..., None] * axis[:, None]
    eligible = (separation > 0.001) & (
        separation < model.open_gap - 2 * (generator.point_radius + opt.clearance_m)
    )
    eligible &= (across.norm(dim=-1) < float(model.pad_half.min())) & (
        (n[None] * axis[:, None]).sum(-1) > 0.2
    )
    rows = []
    cols = []
    for sign in (1, -1):
        merit = torch.where(eligible, sign * separation - across.norm(dim=-1), -torch.inf)
        value, target = merit.topk(min(3, len(p)), dim=1)
        r, c = torch.where(torch.isfinite(value))
        rows.append(r)
        cols.append(target[r, c])
    row, col = torch.cat(rows), torch.cat(cols)
    center = (a[row] + p[col]) / 2
    rotation = _rotations(axis[row], opt.roll_samples, torch)
    c = center[:, None, :].expand(-1, opt.roll_samples, -1).reshape(-1, 3)
    R = rotation.reshape(-1, 3, 3)
    if len(R) > opt.max_candidates:
        ids = torch.as_tensor(rng.choice(len(R), opt.max_candidates, replace=False), device="cuda:0")
        R, c = R[ids], c[ids]
    poses = torch.eye(4, device="cuda:0").repeat(len(R), 1, 1)
    poses[:, :3, :3] = R
    poses[:, :3, 3] = c - torch.einsum(
        "bij,j->bi", R, torch.as_tensor(model.pad_center, device="cuda:0")
    )
    return poses.cpu().numpy()


def _host_metrics(chunks, torch):
    """Transfer all contact diagnostics in one block per dtype, preserving column order."""
    groups = {}
    for name, value in chunks[0].items():
        groups.setdefault(value.dtype, []).append(name)
    arrays = {}
    for names in groups.values():
        block = torch.cat([torch.stack([chunk[name] for name in names]) for chunk in chunks], dim=1)
        arrays.update(zip(names, block.cpu().numpy(), strict=True))
    return {name: arrays[name] for name in chunks[0]}


def contact_scores(generator, poses, p, n, observed, com):
    """Score local support, two independent friction cones and weaker-side seating."""
    torch = generator.torch
    model = generator.geometry
    opt = generator.options
    if not len(poses):
        return {}
    # These constants belong to the observation and gripper, not the pose batch.
    pad_half = model.pad_half - opt.edge_margin_m
    ny, nz = [max(1, math.ceil(2 * float(v) / opt.surface_spacing_m)) for v in pad_half]
    pad_area = 4 * float(np.prod(model.pad_half))
    half = torch.as_tensor(pad_half, device=p.device)
    center = torch.as_tensor(model.pad_center, device=p.device)
    centroid = torch.as_tensor(com, device=p.device)
    transforms = torch.as_tensor(poses, device=p.device)
    gravity = torch.tensor(
        [0.0, 0.0, -1.0], device=p.device, dtype=torch.result_type(centroid, transforms)
    )
    result = []
    for T in transforms.split(96):
        R = T[:, :3, :3]
        c = T[:, :3, 3] + torch.einsum("bij,j->bi", R, center)
        local = torch.einsum("bnj,bjk->bnk", p[None] - c[:, None], R)
        normal = torch.einsum("nj,bjk->bnk", n, R)
        region = (local[..., 1:].abs() < half).all(-1) & (
            local[..., 0].abs() < model.open_gap / 2 - generator.point_radius - opt.clearance_m
        )
        left = torch.where(region, local[..., 0], torch.inf).amin(1)
        right = torch.where(region, local[..., 0], -torch.inf).amax(1)
        width = right - left
        shift = (right + left) / 2
        supports = [
            region
            & (local[..., 0] <= left[:, None] + opt.contact_tolerance_m)
            & (normal[..., 0] < -0.2),
            region
            & (local[..., 0] >= right[:, None] - opt.contact_tolerance_m)
            & (normal[..., 0] > 0.2),
        ]
        cells = torch.floor((local[..., 1:] + half) / opt.surface_spacing_m).long()
        cells = (cells[..., 0] * nz + cells[..., 1]).clamp(0, ny * nz - 1)
        grids = []
        areas = []
        norms = []
        real = []
        for side in supports:
            grid = torch.zeros((len(T), ny * nz), device="cuda:0", dtype=torch.int32)
            grid.scatter_add_(1, cells, side.int())
            occupied = grid > 0
            count = side.sum(1).clamp_min(1)
            grids.append(occupied)
            areas.append(occupied.sum(1) * opt.surface_spacing_m**2)
            norms.append((normal * side[..., None]).sum(1) / count[:, None])
            real.append((side & observed[None]).sum(1) / count)
        overlap = (grids[0] & grids[1]).sum(1) * opt.surface_spacing_m**2
        anti = torch.minimum(-norms[0][:, 0], norms[1][:, 0]).clamp(0, 1)
        outward = (-(norms[0][:, 2] + norms[1][:, 2])).clamp_min(0)
        patch = (torch.minimum(*areas) / pad_area).clamp(0, 1)
        alignment = torch.exp(-(shift / 0.008).square())
        confidence = (real[0] + real[1]) / 2
        contact = (
            (0.65 * patch + 0.35 * anti)
            * alignment
            * (0.65 + 0.35 * confidence)
            / (1 + outward / opt.friction_coefficient)
        )
        arm = centroid - c
        moment = torch.cross(arm, gravity.expand_as(arm), dim=1)
        twist = (moment * R[:, :, 0]).sum(1).abs()
        bend = (moment.square().sum(1) - twist.square()).clamp_min(0).sqrt()
        rho = (torch.minimum(*areas) / math.pi).sqrt().clamp_min(0.002)
        balance = 1 / (1 + (twist / rho).square() + (bend / (width.clamp_min(0) / 2 + rho)).square())
        paired = bilateral(
            local,
            normal,
            supports,
            grids,
            observed,
            pad_half,
            opt.surface_spacing_m,
            opt.friction_coefficient,
            opt.normal_margin_deg,
            opt.contact_policy,
        )
        # Relative overlap is soft: a cropped second surface is not negative evidence.
        opposed = overlap / torch.minimum(*areas).clamp_min(opt.surface_spacing_m**2)
        # Use the actual observed local entry surface, independently of artificial
        # sectional sidewalls. Reward material well inside the jaws, not world height.
        corridor = (
            (local[..., 1].abs() < half[0]) & (local[..., 0].abs() < model.open_gap / 2) & observed
        )
        span = 2 * half[1]
        corridor &= local[..., 2].abs() < 1.5 * span
        depth = (half[1] - local[..., 2]).clamp(0, span)
        top = torch.where(corridor, depth, 0.0).topk(min(3, depth.shape[1]), dim=1).values
        entry = (top.sum(1) / corridor.sum(1).clamp(1, 3) / span).clamp(0, 1)
        score = (
            0.25 * contact
            + 0.25 * paired["cone_fit"]
            + 0.20 * paired["seat_fit"]
            + 0.20 * entry
            + 0.10 * opposed
        )
        slip_penalty = shallow_slip_penalty(
            paired, confidence, half[1], opt.friction_coefficient, opt.contact_policy
        )
        score = (score - slip_penalty).clamp_min(0.0)
        # A pair of measurable extrema is still needed. Area/coherence/overlap
        # are ranking evidence, not a demand for two complete visible pad faces.
        valid = (
            (areas[0] >= opt.surface_spacing_m**2)
            & (areas[1] >= opt.surface_spacing_m**2)
            & (width > 0.001)
            & torch.isfinite(score)
        )
        valid &= ~paired["cone_conflict"] & ~paired["tip_only"]
        result.append(
            dict(
                **paired,
                entry_fit=entry,
                shallow_slip_penalty=slip_penalty,
                valid=valid,
                score=score,
                contact_score=contact,
                balance_score=balance,
                left_area_m2=areas[0],
                right_area_m2=areas[1],
                overlap_area_m2=overlap,
                predicted_width_m=2 * torch.maximum(left.abs(), right.abs()),
                gravity_lever_m=moment.norm(dim=1),
                twist_lever_m=twist,
                observed_support_fraction=confidence,
            )
        )
    return _host_metrics(result, torch)


def evaluate(
    generator,
    points,
    image,
    mask,
    collision_points,
    scene,
    plane,
    com,
    num_grasps,
    seed,
    poses=None,
    *,
    view_mode="top_down",
    free_space_backup=False,
):
    from .generator import _proxy_surface, _surface

    torch = generator.torch
    opt = generator.options
    start = time.perf_counter()
    source = (
        "visible_surface_centroid"
        if plane is None or free_space_backup
        else "uniform_density_height_columns"
        if view_mode == "top_down"
        else "partial_observation_height_columns"
    )
    context = dict(
        view_mode=view_mode,
        center_of_mass_source="provided" if com is not None else source,
        support_available=plane is not None,
    )
    order = ["deepest_depth", "view_approach", "contact", "closure", "background_closure"]
    backing = None
    if free_space_backup:
        from .free_space_probe import backing_plane

        backing, backing_info = backing_plane(image, mask)
        context["backing_hypothesis"] = backing_info
        if backing is None:
            result = generator._empty(start, reason="no_free_space_backing", context=context)
            generator.diagnostics.update(
                requires_bilateral_evidence=False, stage_order=order, open_scene_collision_free=0
            )
            return result
    reference = backing if free_space_backup else plane
    columns = (
        height_columns(
            points,
            reference,
            np.asarray(image.T_world_camera),
            opt.surface_spacing_m,
            require_overhead=view_mode == "top_down",
        )
        if reference is not None and len(points) >= 6 and num_grasps
        else None
    )
    if free_space_backup and columns is None:
        result = generator._empty(start, reason="no_free_space_height_sections", context=context)
        generator.diagnostics.update(
            requires_bilateral_evidence=False, stage_order=order, open_scene_collision_free=0
        )
        return result
    if len(points) < 6 or num_grasps == 0 or (plane is not None and columns is None):
        result = generator._empty(
            start,
            reason="zero_budget" if num_grasps == 0 else "insufficient_observation",
            context=context,
        )
        generator.diagnostics.update(
            requires_bilateral_evidence=False,
            stage_order=order,
            open_scene_collision_free=0,
            screened_poses=np.empty((0, 4, 4), np.float32),
            screened_scores=np.empty(0, np.float32),
            screened_evidence=np.empty(0, dtype="<U24"),
            open_target_passed=np.empty(0, bool),
            final_passed=np.empty(0, bool),
            output_indices=np.empty(0, np.int64),
        )
        return result
    rng = np.random.default_rng(seed)
    with torch.inference_mode():
        actual, n_actual, _ = _surface(
            points, None, np.asarray(image.T_world_camera), None, opt, rng, torch
        )
        if com is None:
            com = (
                actual.mean(0).cpu().numpy()
                if free_space_backup or columns is None
                else columns["center_of_mass"]
            )
        context["center_of_mass_m"] = np.asarray(com, dtype=np.float32)
        proxy, n_proxy = (
            (np.empty((0, 3), np.float32), np.empty((0, 3), np.float32))
            if columns is None
            else section_sides(columns, image, mask, opt.outline_depth_m)
        )
        if free_space_backup and columns is not None:
            from .free_space_probe import supported_sides

            proxy, n_proxy, ray_diagnostic = supported_sides(
                columns, image, mask, opt.outline_depth_m, section_sides
            )
            context["free_space_ray_evidence"] = ray_diagnostic
            if not len(proxy):
                result = generator._empty(start, reason="no_verified_free_space_sides", context=context)
                generator.diagnostics.update(
                    requires_bilateral_evidence=False, stage_order=order, open_scene_collision_free=0
                )
                return result
        if len(proxy):
            proxy, n_proxy = _proxy_surface(proxy, n_proxy, opt, rng, torch)
            p = torch.cat([actual, proxy])
            n = torch.cat([n_actual, n_proxy])
        else:
            p, n = actual, n_actual
        observed = torch.arange(len(p), device="cuda:0") < len(actual)
        if poses is None:
            poses = propose(generator, p, n, plane, scene, rng)
        poses, depth_info = generator._depth_poses(poses, collision_points, scene, seed)
        count = len(poses)
        scores = np.full(count, -1.0, np.float32)
        visible, view_angle = generator._view_approach(poses, np.asarray(image.T_world_camera))
        target = depth_info["depth_passed"].copy()
        accepted = target & visible
        ids = np.flatnonzero(accepted)
        open_scene_count = len(ids)
        metrics = contact_scores(generator, poses[ids], p, n, observed, com)
        all_metrics = {
            k: np.zeros(count, dtype=v.dtype) for k, v in metrics.items() if k not in ("valid", "score")
        }
        if len(ids):
            for k in all_metrics:
                all_metrics[k][ids] = metrics[k]
            scores[ids] = np.where(metrics["valid"], metrics["score"], -1)
            accepted[ids] &= metrics["valid"]
        contact_count = int(accepted.sum())
        geometry_time = time.perf_counter() - start
        closure_count = screen_closure(
            generator,
            poses,
            all_metrics.get("predicted_width_m"),
            accepted,
            observed=points,
            target=collision_points,
            scene=scene,
        )
        chosen = distinct_indices(poses, scores, accepted, num_grasps)
        evidence = np.full(
            count, "free_space_hypothesis" if free_space_backup else "section_hypothesis", dtype="<U24"
        )
        if "observed_support_fraction" in all_metrics:
            evidence[all_metrics["observed_support_fraction"] > 0.8] = "observed_contacts"
        generator.diagnostics = dict(
            configuration=generator._configuration_snapshot,
            constructed=count,
            contact_valid=contact_count,
            open_target_collision_free=int(target.sum()),
            open_scene_collision_free=open_scene_count,
            target_collision_free=closure_count,
            scene_collision_free=int(accepted.sum()),
            stage_order=order,
            view_approach_free=int(visible.sum()),
            view_approach_passed=visible,
            view_approach_angle_deg=view_angle,
            returned=len(chosen),
            point_radius_m=float(generator.point_radius),
            requires_bilateral_evidence=False,
            needs_more_views=not count,
            failure_stage=None if chosen else "collision_or_capture",
            geometry_s=geometry_time,
            total_s=time.perf_counter() - start,
            **depth_info,
            screened_poses=poses.copy(),
            screened_scores=scores,
            screened_evidence=evidence,
            open_target_passed=target,
            final_passed=accepted,
            output_indices=np.asarray(chosen, np.int64),
            evidence=evidence[chosen],
            **{k: v[chosen] for k, v in all_metrics.items()},
            **context,
        )
        return torch.as_tensor(poses[chosen], device="cuda:0").clone(), torch.as_tensor(
            scores[chosen], device="cuda:0"
        ).clone()
