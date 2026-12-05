"""Grasp, approach and lift planning from one observation."""

from collections import Counter
from pathlib import Path
import time
import numpy as np
import torch
from .grasp import prefer_downward_grasps
from .timing import Timings
from .diagnostics import diagnose_collision, save_arrays
from .perception import masked_object_points
from .exit_batch import select_exit
from .motion import upward_cone_directions


CONTACT_IK_BATCH = 512
APPROACH_POSE_BATCH = 32


def _validate_views(robot, snapshot, masks):
    if snapshot.owner is not robot:
        raise ValueError("Observation context belongs to another robot")
    if not snapshot.images or set(masks) != set(snapshot.images):
        raise ValueError("Supply one mask per selected camera")
    for name, frame in snapshot.images.items():
        if np.asarray(masks[name]).dtype != np.bool_ or np.shape(masks[name]) != frame.depth.shape:
            raise ValueError("Object masks must be aligned boolean images")


def _nearby_target_mask(snapshot, name, mask, patch, radius):
    """Restore observed target surface around a narrow hint for local normal estimation."""
    from scipy.spatial import cKDTree
    from .perception import mask_world_points

    pixels, world = mask_world_points(snapshot.images[name], mask)
    root = (world - snapshot.T_world_root[:3, 3]) @ snapshot.T_world_root[:3, :3]
    keep = cKDTree(patch).query(root)[0] <= radius
    expanded = np.zeros(mask.shape, bool)
    expanded[pixels[0][keep], pixels[1][keep]] = True
    return expanded


def _patch_contacts(poses, patch, sweep):
    """Keep proposals whose finger pad can close on the original localized patch."""
    half_width, half_breadth = np.asarray(sweep["extents_open"][:2]) / 2
    tip = sweep["fingertip_depth"]
    keep = []
    for pose in poses:
        local = (patch - pose[:3, 3]) @ pose[:3, :3]
        keep.append(np.any((np.abs(local[:, 0]) <= half_width)
                           & (np.abs(local[:, 1]) <= half_breadth)
                           & (local[:, 2] >= tip - 2 * half_breadth)
                           & (local[:, 2] <= tip + .004)))
    return np.asarray(keep, bool)


def _view_candidates(generator, snapshot, masks, gripper_pose, fingers, seed, timing, sampling=None,
                     *, contact_context=None):
    """Generate per view; keep source identity after conversion to one root frame."""
    sampling = {key: value for key, value in (sampling or {}).items() if value is not None}
    poses, scores, sources, views = [], [], [], {}
    root_from_world = np.linalg.inv(snapshot.T_world_root)
    for name, image in snapshot.images.items():
        if not masks[name].any():
            views[name] = dict(candidates=0, reason="empty_mask")
            continue
        if not np.any(masks[name] & np.isfinite(image.depth) & (image.depth > 0)):
            views[name] = dict(candidates=0, reason="no_target_depth")
            continue
        def generate(mask):
            return timing.call("grasp_generation." + name, generator.generate,
                               image.rgb, mask, name, depth=image.depth,
                               T_world_camera=image.T_world_camera, T_world_root=gripper_pose,
                               joints=fingers, seed=seed, **sampling)

        unavailable = None
        try:
            local, values = generate(masks[name])
        except (FileNotFoundError, RuntimeError) as error:
            if contact_context is None or "Missing GraspGenX checkpoint directory" not in str(error):
                raise
            local, values = [], []
            unavailable = str(error)
        recovered = None
        original_diagnostics = generator.diagnostics.copy()
        # A handful of near-identical narrow-patch proposals can all share an
        # unreachable approach. Preserve them while adding supported alternatives.
        if len(local) < 8 and contact_context is not None:
            full_masks, patch, sweep = contact_context
            radius = sweep["extents_open"][1]
            expanded = _nearby_target_mask(snapshot, name, full_masks[name], patch, radius)
            if np.any(expanded & ~masks[name]):
                try:
                    nearby, nearby_scores = generate(expanded)
                except (FileNotFoundError, RuntimeError) as error:
                    if "Missing GraspGenX checkpoint directory" not in str(error):
                        raise
                    nearby, nearby_scores = [], []
                    unavailable = str(error)
                recovered = dict(context_pixels=int(expanded.sum()), original_pixels=int(masks[name].sum()),
                                 proposals=len(nearby), original_proposals=len(local), radius_m=radius)
                if len(nearby):
                    root_poses = root_from_world @ image.T_world_camera @ nearby
                    keep = _patch_contacts(root_poses, patch, sweep)
                    if keep.any():
                        local = np.concatenate((local, nearby[keep])) if len(local) else nearby[keep]
                        values = np.concatenate((values, nearby_scores[keep])) if len(values) else nearby_scores[keep]
                    recovered["matched_patch"] = int(keep.sum())
        if not len(local):
            views[name] = dict(candidates=0, reason="no_local_contact_candidates",
                               geometry_context=recovered, optional_backend_error=unavailable)
            continue
        metadata = generator.diagnostics if generator.diagnostics.get("backend") else original_diagnostics
        intrinsic = metadata.get("camera_K")
        if intrinsic is not None and not np.allclose(intrinsic, image.K, rtol=1e-6, atol=1e-5):
            raise ValueError(f"Grasp generator camera intrinsics differ from observation: {name}")
        poses.append(root_from_world @ image.T_world_camera @ local)
        scores.append(values)
        sources.extend(dict(camera_id=name, index=i) for i in range(len(local)))
        effective = metadata.get("sampling") or metadata.get("stages", {}).get(
            "geometry", {}
        ).get("configuration", {}).get("grasping", {})
        views[name] = dict(
            candidates=len(local),
            geometry_context=recovered, optional_backend_error=unavailable,
            backend=metadata.get("backend", "geometry"),
            sampling={
                key: effective.get(key, sampling.get(key))
                for key in ("max_candidates", "max_anchors", "roll_samples")
            },
        )
        if intrinsic is not None:
            views[name]["camera_K"] = np.asarray(intrinsic).tolist()
    return (
        np.concatenate(poses) if poses else np.empty((0, 4, 4), np.float32),
        np.concatenate(scores) if scores else np.empty(0, np.float32),
        sources,
        views,
    )


def _observed_geometry(robot, snapshot, masks, config_path, timing, stage, environment=None, target=None):
    """Build the observed environment and its target attachment."""
    supplied_environment = environment is not None
    if environment is None:
        environment = timing.call(
            stage + "_vamp_environment",
            robot.prepare_vamp_environment,
            context=snapshot,
            config_path=config_path,
        )
    if target is None:
        target = timing.call(
            stage + "_mask_association", masked_object_points, environment.pointcloud, snapshot, masks
        )
    attachment = timing.call(
        stage + "_attachment", robot.points_to_attachment, target, context=snapshot, config_path=config_path
    )
    low, high = environment.query_radius_range
    radii = attachment["spheres"][:, 3]
    if radii.min() < low or radii.max() > high:
        if supplied_environment:
            from .geometry import PlanningGeometry

            environment = PlanningGeometry(
                robot,
                snapshot,
                environment.pointcloud,
                target,
                point_radius=environment.point_radius,
                query_radius_range=(min(low, float(radii.min())), max(high, float(radii.max()))),
            )
            return environment, target, attachment
        environment = timing.call(
            stage + "_vamp_radius_range",
            robot.prepare_vamp_environment,
            context=snapshot,
            config_path=config_path,
            query_radius_range=(min(low, float(radii.min())), max(high, float(radii.max()))),
        )
    return environment, target, attachment


def _contact_candidates(robot, fingers, root_grasps, target_cloud, *, point_radius, timing, rejected):
    """Estimate contact only inside the open sweep; retain candidate IDs.

    Remote target surfaces are not contacts for this local grasp. They remain
    in the unmodified scene used by full-robot IK and approach collision checks.
    This estimate does not certify collision freedom or a stable grasp.
    """
    descriptor = robot.get_parameters()["gripper"]
    sweep = descriptor["sweep"]
    low = np.array(sweep["offset_open"]) - np.array(sweep["extents_open"]) / 2
    high = np.array(sweep["offset_open"]) + np.array(sweep["extents_open"]) / 2
    opened = np.array([descriptor["open"][n] for n in fingers])
    closed = np.array([descriptor["close"][n] for n in fingers])
    travel = sum(abs(descriptor["open"][n]-descriptor["close"][n]) for n in descriptor["open"])
    rest_bias = travel - sweep["extents_open"][0]
    nominal = {}
    with timing.measure("grasp_contact_screen"):
        for i, pose in enumerate(root_grasps):
            points = (target_cloud - pose[:3, 3]) @ pose[:3, :3]
            # Bound the closing axis too: a far cup wall outside the fingers
            # must not inflate the width of a local wall/rim pinch.
            slab = points[
                (points[:, 0] >= low[0])
                & (points[:, 0] <= high[0])
                & (points[:, 1] >= low[1])
                & (points[:, 1] <= high[1])
                & (points[:, 2] >= low[2])
                & (points[:, 2] <= high[2])
            ]
            if not len(slab):
                rejected["no_observed_contact_slab"] += 1
                continue
            # Reserve the configured point radius as inward estimation margin.
            fraction = (2 * np.max(abs(slab[:, 0])) + rest_bias - 2 * point_radius) / travel
            if not 0 < fraction <= 1:
                rejected["holding_width"] += 1
                continue
            nominal[i] = closed + fraction * (opened - closed)
    return nominal


def _seat_contact_patch(poses, points, sweep):
    """Seat fingertip-only observations in the pad before complete IK/path checks."""
    shifted = poses.copy()
    width, breadth, _ = sweep["extents_open"]
    tip = sweep["fingertip_depth"]
    for pose in shifted:
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        slab = local[(abs(local[:, 0]) < width / 2)
                     & (abs(local[:, 1]) < breadth / 2)
                     & (local[:, 2] >= sweep["offset_open"][2])
                     & (local[:, 2] <= tip + .004)]
        if len(slab):
            shallow = float(np.quantile(slab[:, 2], .1))
            advance = np.clip(shallow - (tip - .012), 0., .013)
            pose[:3, 3] += advance * pose[:3, 2]
    return shifted


def _reverse_approach_targets(contact, pregrasp, steps):
    """Retain the Cartesian approach grid, ordered contact -> pregrasp.

    The contact joint seed supplies the first state. Include the pregrasp target
    and exclude the contact target; approach fingers and static context do not
    change during this reversible geometric segment.
    """
    targets = np.repeat(contact[:, None], steps, axis=1)
    fractions = np.linspace(0., 1., steps + 1)[1:]
    targets[:, :, :3, 3] += fractions[None, :, None] * (
        pregrasp[:, :3, 3] - contact[:, :3, 3])[:, None, :]
    return targets


def plan_grasp(
    robot,
    generator,
    snapshot,
    masks,
    *,
    settings,
    seed=0,
    timing=None,
    directory=None,
    environment=None,
    planning_state=None,
    object_points=None,
    exit_directions=None,
    provided_candidates=None,
    full_target_masks=None,
    debug=False,
):
    """Plan open-gripper transit, approach and attached lift from one observation.

    Optional sampling settings override generator defaults. directory saves
    planning inputs and candidates; planning_state supplies the joint reference."""
    timings = timing if timing is not None else Timings()
    directory = None if directory is None else Path(directory)
    start_time = time.perf_counter()
    mp = robot.motion_planning
    state = snapshot if planning_state is None else planning_state
    measured, q = state.joints, state.configuration.configuration
    _validate_views(robot, snapshot, masks)
    base = snapshot.T_world_root
    current_gripper = robot.gripper_root_poses(
        snapshot.configuration.configuration[None], T_world_root=snapshot.T_world_root
    )[0]
    fingers = tuple(robot.get_parameters().get("planning_gripper_joint_names", robot.get_parameters()["gripper_joint_names"]))
    finger_indices = [robot.joint_names.index(n) for n in fingers]
    arm_indices = [robot.joint_names.index(n) for n in mp.ik_joint_names]
    grasp_to_eef = np.linalg.inv(current_gripper) @ base @ snapshot.T_root_eef
    sampling = {
        key: settings[key]
        for key in ("max_candidates", "max_anchors", "roll_samples")
        if settings.get(key) is not None
    }
    if provided_candidates is None:
        options = {}
        if full_target_masks is not None:
            patch = masked_object_points(object_points, snapshot, masks)
            if len(patch):
                options["contact_context"] = (full_target_masks, patch, robot.get_parameters()["gripper"]["sweep"])
        root_grasps, scores, sources, views = _view_candidates(
            generator,
            snapshot,
            masks,
            current_gripper,
            dict(zip(fingers, q[finger_indices])),
            seed,
            timings,
            sampling,
            **options,
        )
    else:
        root_grasps, scores, sources, views = provided_candidates
    if settings.get("seat_contact_patch"):
        root_grasps = _seat_contact_patch(root_grasps, object_points, robot.get_parameters()["gripper"]["sweep"])
    raise_m = settings.get("grasp_raise_m", 0.0)
    if raise_m:
        root_grasps = root_grasps.copy()
        root_grasps[:, :3, 3] += raise_m * base[2, :3]
    if directory is not None:
        save_arrays(
            directory / "candidates.npz",
            root_poses=root_grasps,
            scores=scores,
            camera_ids=np.array([r["camera_id"] for r in sources]),
            source_indices=np.array([r["index"] for r in sources], dtype=int),
        )
    diagnostics = dict(
        candidates=len(root_grasps),
        views=views,
        candidate_sources=sources,
        grasp_seconds=time.perf_counter() - start_time,
        rejected=Counter(),
        checked=[],
        settings=dict(
            grasp_raise_m=raise_m,
            sampling_overrides=sampling,
            sampling_by_view={name: view.get("sampling") for name, view in views.items()},
        ),
    )
    if not len(root_grasps):
        return None, diagnostics
    base_environment, target_cloud, attachment_observed = _observed_geometry(
        robot,
        snapshot,
        masks,
        Path(settings["config_path"]),
        timings,
        "initial",
        environment=environment,
        target=object_points,
    )
    raw, pcd = base_environment.raw_pointcloud, base_environment.pointcloud
    holding_environment = timings.call(
        "nominal_payload_environment", base_environment.derive, attachment_observed, include_attachment=False
    )
    carried_pcd = holding_environment.pointcloud
    object_in_root = snapshot.T_root_eef @ attachment_observed["T_eef_object"]
    balls = attachment_observed["spheres"]
    radius_range = base_environment.query_radius_range
    if directory is not None:
        save_arrays(
            directory / "environment.npz",
            raw=raw,
            filtered=pcd,
            carried=carried_pcd,
            object_points=target_cloud,
            spheres=balls,
            T_root_object=object_in_root,
            q_observed=measured,
            q_reference=q,
        )
    diagnostics.update(
        points=len(raw),
        filtered_points=len(pcd),
        carried_points=len(carried_pcd),
        object_points=len(target_cloud),
        attachment_spheres=len(balls),
        camera_ids=list(snapshot.images),
        vamp_environments=[
            dict(stage="initial", **base_environment.metrics),
            dict(stage="nominal_payload", **holding_environment.metrics),
        ],
    )
    collision_source = dict(
        pointcloud=pcd,
        point_radius=settings["point_radius_m"],
        source_q=snapshot.joints,
        source_observation_id=snapshot.observation_id,
        target_points=target_cloud,
        query_radius_range=radius_range,
    )

    def failure_evidence(phase, failed_q, failed_context, geometry):
        if not debug:
            return
        # One representative per stage.
        records = diagnostics.setdefault("collision_diagnostics", {})
        if phase not in records:
            records[phase] = timings.call(
                "diagnose_" + phase,
                diagnose_collision,
                mp,
                phase=phase,
                context=failed_context,
                current_q=failed_q,
                **geometry,
            )
            records[phase]["failed_solution_available"] = phase not in (
                "grasp_ik_reference",
                "pregrasp_ik_reference",
                "approach_track_start",
                "transit_plan",
            )

    target_eef = root_grasps @ grasp_to_eef
    pre = root_grasps.copy()
    pre[:, :3, 3] -= settings["approach_m"] * pre[:, :3, 2]
    pre_eef = pre @ grasp_to_eef
    grip = dict(zip(fingers, q[finger_indices]))
    # Screen open grasps against the observed scene, not the carried-object cloud.
    context = base_environment.context
    eligible = []
    grasp_solutions = {}
    nominal = _contact_candidates(
        robot,
        fingers,
        root_grasps,
        target_cloud,
        point_radius=settings["point_radius_m"],
        timing=timings,
        rejected=diagnostics["rejected"],
    )
    contact_indices = np.asarray(list(nominal), dtype=int)
    diagnostics["contact_feasible_candidates"] = contact_indices.tolist()
    diagnostics["grasp_ik_targets"] = len(contact_indices)
    for chunk in range(0, len(contact_indices), CONTACT_IK_BATCH):
        group = contact_indices[chunk : chunk + CONTACT_IK_BATCH]
        direct = timings.call(
            "grasp_batch_ik",
            mp.ik,
            target_eef[group],
            batch_size=len(group),
            gripper=grip,
            reference_joints=q,
            context=context,
            num_retries=8,
            num_solutions=None,
        )
        direct_indices, direct_states = direct.valid_indices, direct.valid_solutions
        # All planned configurations retain the open fingers.
        for local, i in enumerate(group):
            rows = np.flatnonzero(direct_indices[:, 0] == local)
            if len(rows):
                eligible.append(int(i))
                grasp_solutions[int(i)] = direct_states[rows].copy()
            else:
                diagnostics["rejected"]["grasp_ik"] += 1
    diagnostics["grasp_ik_candidates"] = eligible
    print(f"  grasp IK feasible: {len(eligible)}/{len(root_grasps)}", flush=True)
    # Rank without pose pruning: keep up to two grasp-end arm branches per pose.
    weight = settings.get("grasp_orientation_weight", 1.0)
    with timings.measure("candidate_ranking"):
        eligible, downward_angles = prefer_downward_grasps(
            eligible, root_grasps, base, scores, orientation_weight=weight
        )
        weighted_scores = scores + weight * np.cos(np.deg2rad(downward_angles))
    diagnostics["candidate_priority"] = dict(
        policy="geometry_score_plus_weighted_down_alignment",
        orientation_weight=weight,
        geometry_scores=np.asarray(scores).tolist(),
        weighted_scores=weighted_scores.tolist(),
        ordered_candidates=eligible,
        approach_angle_from_down_deg=downward_angles.tolist(),
        pose_batch_size=APPROACH_POSE_BATCH,
        contact_ik_batch_size=CONTACT_IK_BATCH,
        maximum_arm_branches_per_pose=2,
    )
    lift_directions = (upward_cone_directions(base[:3, :3]) if exit_directions is None
                       else np.asarray(exit_directions))
    for offset in range(0, len(eligible), APPROACH_POSE_BATCH):
        group = np.asarray(eligible[offset : offset + APPROACH_POSE_BATCH], dtype=int)
        lo = int(group[0])
        print(f"  IK/plan original candidates {group.tolist()}", flush=True)
        torch.manual_seed(seed + lo)
        # Reuse feasible open-gripper contact IK instead of discarding it and
        # independently choosing a pregrasp branch. Resolve the constrained end
        # before spending transit effort on a branch that cannot reach contact.
        solutions, source = [], []
        for candidate in group:
            rows = grasp_solutions[int(candidate)]
            nearest = np.argsort(np.linalg.norm(rows[:, arm_indices] - q[arm_indices], axis=1))[:2]
            solutions.extend(rows[nearest])
            source.extend([candidate] * len(nearest))
        solutions, source = np.asarray(solutions), np.asarray(source, dtype=int)
        approach_steps = max(1, int(np.ceil(settings["approach_m"] / settings["track_spacing_m"])))
        reverse_targets = _reverse_approach_targets(target_eef[source], pre_eef[source], approach_steps)
        tracked = timings.call(
            "approach_track_ik",
            mp.ik_track,
            reverse_targets,
            solutions,
            batch_size=len(solutions),
            num_retries=1,
            retry_configs=solutions[:, None, arm_indices],
            context=context,
            max_joint_step=0.35,
        )
        # Native tracking checked states and connecting segments in the same
        # static open-gripper context. Reverse only this geometric path, not
        # closure, attachment changes, lift, or timed execution commands.
        completed = {
            int(i): path[::-1].copy()
            for (i, _), path in zip(tracked.valid_indices, tracked.valid_trajectories)
        }
        print(f"    reverse approach tracks: {len(completed)}", flush=True)
        for j in range(len(solutions)):
            if j not in completed:
                failure_evidence("approach_track_start", solutions[j], context, collision_source)
                diagnostics["rejected"]["approach_track"] += 1
        active = np.array(sorted(completed), dtype=int)
        if not len(active):
            continue
        # Connect to the actual solved pregrasp, not an independent IK solution
        # or a nominal pose. This keeps transit/approach exactly joint-continuous.
        transit = timings.call(
            "pregrasp_rrtc",
            mp.plan_trajectory,
            q,
            np.array([completed[j][0] for j in active]),
            batch_size=len(active),
            time_limit=1.0,
            context=context,
            lock_joints=fingers,
        )
        by_goal = dict(zip(transit.goal_indices, transit.trajectories))
        print(f"    transit plans: {len(by_goal)}", flush=True)
        diagnostics["rejected"]["transit_plan"] += len(active) - len(by_goal)
        if not by_goal:
            failure_evidence("transit_plan", q, context, collision_source)
            continue
        def prepare_lift(goal):
            end = completed[active[goal]][-1].copy()
            attached = dict(spheres=balls, T_eef_object=np.linalg.inv(mp.eefk(end[None])[0]) @ object_in_root)
            ctx = mp.fork_context(holding_environment.context, attachment=attached)
            return end, ctx, attached

        chosen, lift_info = select_exit(
            mp, sorted(by_goal), prepare_lift, lift_directions, settings.get("lift_m", 0.0),
            settings["track_spacing_m"], width=2, timing=timings, label="attached_lift_plan")
        diagnostics["rejected"]["lift_path"] += lift_info.get("preceding_rejected", 0)
        if chosen is None:
            diagnostics["last_lift_failure"] = lift_info
            continue
        goal, lift_path, lift_context, attached = chosen
        j = active[goal]
        candidate = int(source[j])
        approach = completed[j]
        end = approach[-1]
        row = dict(candidate=candidate, score=float(scores[candidate]), source=sources[candidate],
                   weighted_score=float(weighted_scores[candidate]),
                   approach_angle_from_down_deg=float(downward_angles[candidate]))
        row["lift"] = lift_info
        diagnostics["checked"].append(row)
        diagnostics["planning_seconds"] = time.perf_counter() - start_time - diagnostics["grasp_seconds"]
        row["planned_gripper"] = end[finger_indices].tolist()
        diagnostics["selected"] = row
        diagnostics["tracking"] = dict(
            solve_direction="grasp_to_pregrasp",
            execution_direction="pregrasp_to_grasp",
            approach_steps=approach_steps,
            approach_spacing_m=float(
                np.linalg.norm(target_eef[candidate, :3, 3] - pre_eef[candidate, :3, 3]) / approach_steps
            ),
        )
        return dict(
            transit=by_goal[goal],
            approach=approach,
            lift=lift_path,
            lift_context=lift_context,
            attachment=attached,
            T_root_object=object_in_root,
            pointcloud=carried_pcd,
            query_radius_range=radius_range,
            fingers=fingers,
            finger_indices=finger_indices,
            arm_indices=arm_indices,
            target_points=target_cloud,
            approach_context=context,
            approach_collision_source=collision_source,
        ), diagnostics
    diagnostics["planning_seconds"] = time.perf_counter() - start_time - diagnostics["grasp_seconds"]
    return None, diagnostics
