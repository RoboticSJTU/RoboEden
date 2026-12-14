"""Support-surface placement from current observations and a held-object estimate."""

from pathlib import Path
import tomllib
import numpy as np
from .timing import Timings
from .exit_batch import select_exit
from .diagnostics import diagnose_collision, save_arrays
from .placement import placement_candidates
from .motion import upward_cone_directions, translation_tracks


def plan_empty_retreat(
    robot, start, scene, *, lift_m, motion, up, point_radius, query_radius_range, directory=None,
    directions=None, num_seeds=12,
):
    """Plan before release, with the placed cloud and an open, unattached robot."""
    if lift_m == 0:
        return np.asarray(start)[None].copy(), dict(distance_m=0.0)
    mp = robot.motion_planning
    filtered = mp.filter_self_from_pointcloud(scene, start, point_radius=point_radius)
    context = mp.prepare_context(
        pointcloud=filtered, point_radius=point_radius, query_radius_range=query_radius_range
    )
    steps = max(1, int(np.ceil(lift_m / motion["track_spacing_m"])))
    directions = np.asarray([up] if directions is None else directions)
    targets = translation_tracks(mp.eefk(start[None])[0], directions, lift_m, steps)
    track = mp.ik_track(targets, start, num_retries=num_seeds, context=context)
    indices = track.valid_indices
    path = direction = None
    if len(indices):
        group, retry = indices[0]
        path = track.trajectories[group, retry]
        direction = directions[group].tolist()
    if directory is not None:
        save_arrays(
            directory,
            before_robot_filter=scene,
            filtered=filtered,
            start=start,
            targets=targets,
            retreat_path=np.empty((0, len(start))) if path is None else path,
        )
    return path, dict(failures=track.failure_reasons.tolist(), environment_points=len(filtered),
                      direction_root=direction, direction_count=len(directions), seed_batches=[num_seeds],
                      start_collision=bool(np.all(track.failure_reasons == "start_collision")))


def _release_context(mp, payload_environment, robot_context, placed, release_q, point_radius):
    """Construct the exact open-gripper release cloud, without modifying its source."""
    environment = payload_environment.pointcloud
    scene = np.vstack((environment, placed))
    if getattr(payload_environment, "updatable_pointcloud", False):
        # This geometry owns a freshly built, ordered CAPT whose first IDs
        # are the environment rows. Fork before edits: other endpoints,
        # transit and descent must never see this predicted release.
        keep = mp.filter_self_from_pointcloud(scene, release_q, point_radius=point_radius, return_indices=True)
        cut = np.searchsorted(keep, len(environment))
        remove = np.ones(len(environment), bool)
        remove[keep[:cut]] = False
        ctx = mp.fork_context(robot_context, attachment=None)
        mp.update_pointcloud(ctx, remove_ids=np.flatnonzero(remove), add_points=placed[keep[cut:] - len(environment)])
    else:
        filtered = mp.filter_self_from_pointcloud(scene, release_q, point_radius=point_radius)
        ctx = mp.prepare_context(pointcloud=filtered, point_radius=point_radius,
                                 query_radius_range=payload_environment.query_radius_range)
    return ctx


def _contact_paths(mp, contact, source, states, gaps, normal, *, arm, motion, timing, diagnostics):
    """Track held-object contact -> hover; return forward descent joint paths."""
    starts = states.copy()
    paths = [np.array([s]) for s in starts]
    valid = np.ones(len(starts), bool)
    steps = max(1, int(np.ceil(gaps[source].max() / motion["track_spacing_m"])))
    diagnostics.update(
        motion_settings=motion,
        contact_ik_steps=steps,
        contact_solve_direction="contact_to_hover",
        contact_execution_direction="hover_to_contact",
        max_contact_ik_spacing_m=float(gaps[source].max() / steps),
    )
    for fraction in np.linspace(0, 1, steps + 1)[1:]:
        active = np.flatnonzero(valid)
        if not len(active):
            break
        target = contact[source[active]].copy()
        target[:, :3, 3] += normal * gaps[source[active], None] * fraction
        result = timing.call(
            "place_contact_ik",
            mp.ik_kinematics,
            target,
            retry_configs=starts[active][:, None, arm],
            num_retries=1,
            solver_options={"pos_tolerance": 0.001, "rot_tolerance": 0.01},
            batch_size=len(active),
        )
        low, high = mp.limits[arm].T
        for j, index in enumerate(active):
            solved = result.solutions[j, 0]
            # Collision checks follow once complete strokes are available.
            if (
                not result.converged[j, 0]
                or np.any(solved < low - 1e-6)
                or np.any(solved > high + 1e-6)
                or np.max(abs(solved - starts[index, arm])) > 0.25
            ):
                valid[index] = False
                continue
            starts[index, arm] = solved
            paths[index] = np.vstack((paths[index], starts[index]))
    return [path[::-1].copy() for path in paths], valid


def _wrist_clear_poses(mp, q, arm, finger_ids, opened, poses, environment, radius):
    """Screen rigid wrist spheres at both jaw widths before expensive full-arm IK.

    Several distinct arm configurations identify sphere centers invariant in
    EEF coordinates. A 2-mm penetration allowance retains near-boundary poses
    for the authoritative full-arm and opening checks below.
    """
    from scipy.spatial import cKDTree

    probes = np.repeat(q[None], len(arm) + 1, axis=0)
    for i, joint in enumerate(arm):
        lo, hi = mp.limits[joint]
        probes[i + 1, joint] += 0.31 if q[joint] + 0.31 < hi else -0.31
    rigid_balls = []
    for fingers in (q[finger_ids], opened):
        probes[:, finger_ids] = fingers
        eefs, balls = mp.eefk(probes), mp.fk(probes)
        local = (balls[:, :, :3] - eefs[:, None, :3, 3]) @ eefs[:, :3, :3]
        rigid = np.max(np.linalg.norm(local - local[0], axis=2), axis=0) < 2e-5
        rigid_balls.extend(np.column_stack((local[0, rigid], balls[0, rigid, 3])))
    if not rigid_balls:
        return np.ones(len(poses), bool)
    balls = np.unique(np.round(rigid_balls, decimals=5), axis=0)
    # A single penetrating sphere rules out the pose. Check larger spheres
    # first, skipping the remaining queries only after that exact rejection.
    balls = balls[np.argsort(-balls[:, 3], kind="stable")]
    tree = cKDTree(environment)
    keep = np.ones(len(poses), bool)
    for offset in range(0, len(balls), 8):
        group = balls[offset:offset + 8]
        active = np.flatnonzero(keep)
        if not len(active):
            break
        for start in range(0, len(active), 2048):
            indices = active[start:start + 2048]
            batch = poses[indices]
            centers = group[None, :, :3] @ batch[:, :3, :3].transpose(0, 2, 1) + batch[:, None, :3, 3]
            distances = tree.query(centers.reshape(-1, 3), distance_upper_bound=group[:, 3].max() + radius)[0]
            keep[indices] = np.all(distances.reshape(len(indices), -1) >= group[:, 3] + radius - .002, axis=1)
    return keep


def plan_placement(
    robot,
    snapshot,
    *,
    config_path,
    motion,
    gripper_vertices=None,
    timing=None,
    directory=None,
    environment,
    payload,
    target_points=None,
    retreat_m=0.12,
    pose_sampling=None,
    center_on_support=False,
    stack=False,
    candidate_generator=None,
    shelf=False,
    tall_shelf_payload=False,
    clear_sliding_door=False,
    entry_aligned_gap=None,
    debug=False,
):
    """Plan transit, descent, release and retreat before execution.

    Payload contact is allowed only with the destination plane. Each contact pose
    keeps its closest feasible IK branch; table sites retain up to eight safe orientations.
    """
    if candidate_generator is None:
        candidate_generator = placement_candidates
    config_path = Path(config_path)
    timing = timing if timing is not None else Timings()
    directory = None if directory is None else Path(directory)
    mp = robot.motion_planning
    measured = snapshot.joints
    q = snapshot.configuration.configuration
    base_environment = environment
    object_points = payload.get("support_points", payload["object_points"])
    attachment = payload["attachment"]
    evidence = payload.get("evidence", {})
    raw = base_environment.raw_pointcloud
    payload_environment = timing.call("place_payload_environment", base_environment.derive, attachment)
    environment = payload_environment.pointcloud
    shared = tomllib.loads(config_path.read_text())
    point_radius = shared["motion_planning"]["point_radius_m"]
    up = snapshot.T_world_root[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    with timing.measure("place_support_geometry"):
        geometry_options = dict(
            support_normal=payload.get("support_normal", up),
            target_points=target_points,
            pose_sampling=pose_sampling,
            center_on_support=center_on_support,
        )
        geometry_options["stack"] = stack
        if shelf:
            # Sites in a cubby may be only a few centimetres apart. Favour an
            # upright release and a small fall inside the available headroom.
            geometry_options.update(
                bottom_gap_m=0.010,
                shelf_settling_clearance=True,
                clear_sliding_door=clear_sliding_door,
                pose_sampling=dict(pose_sampling or {}, minimum_site_gap_m=0.035,
                                   grid_spacing_m=0.020, tilt_angles_deg=(0, -20, 20, -45, 45, -90, 90),
                                   tilt_axes_deg=(0, 45, 90, 135), minimum_hover_m=0.003),
            )
        if tall_shelf_payload:
            # A high centre of mass needs a near-level base on release. Search
            # more sites and headings through the shelf before allowing a lean.
            geometry_options["bottom_gap_m"] = .006
            geometry_options["pose_sampling"].update(grid_spacing_m=.012, minimum_site_gap_m=.012,
                max_sites=70, yaw_samples=60, tilt_angles_deg=(0, -6, 6),
                tilt_axes_deg=(0, 60, 120))
            geometry_options["extend_footprint_support"] = True
        if entry_aligned_gap is not None:
            # Try an approach-aligned wrist when object-upright attitudes
            # collide with the ceiling or put the open fingers below the shelf.
            geometry_options["bottom_gap_m"] = entry_aligned_gap
            geometry_options["pose_sampling"].update(
                entry_heading=np.median(target_points, axis=0),
                grid_spacing_m=0.018, minimum_site_gap_m=0.018, max_sites=90,
            )
        if gripper_vertices is not None:
            root_gripper = (
                np.linalg.inv(snapshot.T_world_root)
                @ robot.gripper_root_poses(q[None], T_world_root=snapshot.T_world_root)[0]
            )
            eef_gripper = np.linalg.inv(snapshot.T_root_eef) @ root_gripper
            vertices = gripper_vertices.reshape(-1, 3) @ eef_gripper[:3, :3].T + eef_gripper[:3, 3]
            geometry_options["gripper_vertices"] = vertices
        try:
            contact, gaps, diagnostics = candidate_generator(
                environment, object_points, snapshot.T_root_eef, attachment,
                up, point_radius, **geometry_options,
            )
        except ValueError as error:
            if str(error) not in (
                "table_plane_not_found",
                "no_observed_table_site",
                "release_height_exceeds_allowance",
                "support_geometry_degenerate",
                "centered_placement_requires_target_support",
            ):
                raise
            if (str(error) != "no_observed_table_site" or stack or shelf
                    or target_points is None or candidate_generator is not placement_candidates):
                return None, dict(reason=str(error))
            # A box can specify the desired center without enclosing the whole payload.
            try:
                contact, gaps, diagnostics = candidate_generator(
                    environment, object_points, snapshot.T_root_eef, attachment,
                    up, point_radius, **geometry_options, extend_footprint_support=True,
                )
            except ValueError as retry_error:
                if str(retry_error) == "no_observed_table_site":
                    return None, dict(reason=str(retry_error))
                raise
    diagnostics["payload_evidence"] = evidence
    samples = diagnostics.pop("samples")
    diagnostics["vamp_environments"] = [
        dict(stage="place", **base_environment.metrics),
        dict(stage="place_payload", **payload_environment.metrics),
    ]
    support_plane = diagnostics.get("table_plane")
    normal = np.array(support_plane[:3] if support_plane is not None else diagnostics["approach_direction"])
    if "withdraw_direction" in diagnostics:
        normal = np.asarray(diagnostics["withdraw_direction"])
    hover = contact.copy()
    hover[:, :3, 3] += gaps[:, None] * normal
    if directory is not None:
        save_arrays(
            directory / "placement_input.npz",
            environment=environment,
            object_points=object_points,
            contact=contact,
            hover=hover,
            gaps=gaps,
            q=q,
            measured=measured,
            T_root_eef=snapshot.T_root_eef,
            **attachment,
        )
    context = payload_environment.context
    collision_source = dict(
        pointcloud=environment,
        point_radius=point_radius,
        source_q=None,
        source_observation_id=snapshot.observation_id,
        attachment=attachment,
        target_points=payload["object_points"],
        attachment_reference_q=q,
        query_radius_range=payload_environment.query_radius_range,
    )

    def failure_evidence(phase, failed_context=context, failed_q=q, **overrides):
        if not debug:
            return
        diagnostics["collision_diagnostics"] = timing.call(
            "diagnose_" + phase,
            diagnose_collision,
            mp,
            phase=phase,
            context=failed_context,
            current_q=failed_q,
            **dict(collision_source, **overrides),
        )

    profile = robot.get_parameters()
    fingers = profile.get("planning_gripper_joint_names", profile["gripper_joint_names"])
    finger_ids = [robot.joint_names.index(n) for n in fingers]
    arm = [robot.joint_names.index(n) for n in mp.ik_joint_names]
    if tall_shelf_payload:
        # The wrist enters from outside. Screen backwards-facing approaches
        # before testing each rigid wrist sphere against the point cloud.
        inward = np.median(target_points, axis=0)
        inward -= up * (inward @ up)
        inward /= max(np.linalg.norm(inward), 1.e-9)
        facing = contact[:, :3, 2] @ inward > .55
        contact, hover, gaps = contact[facing], hover[facing], gaps[facing]
        samples = [s for s, ok in zip(samples, facing) if ok]
        if not len(contact):
            return None, dict(diagnostics, reason="no_front_facing_release")
    if entry_aligned_gap is not None or tall_shelf_payload:
        opened = np.array([profile["gripper"]["open"][name] for name in fingers])
        with timing.measure("shelf_wrist_screen"):
            keep = _wrist_clear_poses(mp, q, arm, finger_ids, opened, contact, environment, point_radius)
        diagnostics.update(wrist_screen_input=len(keep), wrist_screen_kept=int(keep.sum()))
        contact, hover, gaps = contact[keep], hover[keep], gaps[keep]
        samples = [sample for sample, admissible in zip(samples, keep) if admissible]
        if not len(contact):
            return None, dict(diagnostics, reason="no_clear_shelf_wrist_pose")
    # The contact endpoint is more constrained than hover, but its payload may
    # legitimately touch the support plane. Check the robot against the full
    # scene and the payload against non-support obstacles, exactly as for the
    # descent; do not reject contact using the transit attachment context.
    with timing.measure("place_robot_only_context"):
        robot_context = mp.fork_context(context, attachment=None)
    obstacle_points = environment
    if support_plane is not None:
        plane = np.asarray(support_plane)
        obstacle_points = environment[np.abs(environment @ plane[:3] + plane[3]) > point_radius + 0.004]
    payload_contact_context = mp.prepare_context(
        pointcloud=obstacle_points,
        point_radius=point_radius,
        query_radius_range=payload_environment.query_radius_range,
        attachment=attachment,
    )
    # Up to 512 poses x 8 seeds per GPU call; bound peak solver memory
    # without discarding any geometrically viable release pose.
    states, source = [], []
    counts = dict(converged=0, within_limits=0, collision_checked=0, collision_free=0)
    rejected = 0
    failed_q = q
    for offset in range(0, len(contact), 512):
        targets = contact[offset:offset + 512]
        ik = timing.call(
            "place_batch_ik", mp.ik, targets, gripper=dict(zip(fingers, q[finger_ids])),
            reference_joints=q, num_retries=8, num_solutions=None, context=robot_context,
            solver_options={"pos_tolerance": 0.001, "rot_tolerance": 0.01}, batch_size=len(targets),
        )
        for key in counts:
            mask = ik.ik.converged if key == "converged" else getattr(ik, key)
            counts[key] += int(np.count_nonzero(mask))
        valid_states = ik.valid_solutions
        if not len(valid_states):
            failed = np.argwhere(ik.ik.converged & ik.within_limits)
            if len(failed):
                failed_q = ik.solutions[tuple(failed[0])]
            continue
        clear = np.asarray(mp.validate(valid_states, context=payload_contact_context), dtype=bool)
        rejected += int(np.count_nonzero(~clear))
        rows = np.flatnonzero(clear)
        ids = ik.valid_indices[rows, 0]
        costs = np.linalg.norm(valid_states[rows][:, arm] - q[arm], axis=1)
        order = np.lexsort((costs, ids))
        unique, first = np.unique(ids[order], return_index=True)
        states.extend(valid_states[rows[order[first]]])
        source.extend(offset + unique)
    diagnostics.update(contact_endpoint_payload_rejected=rejected, ik_targets=len(contact),
                       ik_feasible_targets=len(states), contact_ik_counts=counts)
    if not states:
        failure_evidence("place_contact_start", robot_context, failed_q=failed_q, attachment=None)
        return None, diagnostics
    states, source = np.asarray(states), np.asarray(source)
    # Solve contact strokes before shortlisting transit goals. This preserves
    # alternate safe orientations instead of searching toward colliding strokes.
    paths, valid = _contact_paths(
        mp,
        contact,
        source,
        states,
        gaps,
        normal,
        arm=arm,
        motion=motion,
        timing=timing,
        diagnostics=diagnostics,
    )
    successes = np.flatnonzero(valid)
    if not len(successes):
        diagnostics["contact_ik_failed"] = True
        return None, diagnostics
    # Transit must end at the actual solved hover with full payload coverage.
    # Contact-plane allowance does not carry over into transit/hover.
    states = np.asarray([path[0] for path in paths])
    hover_clear = np.asarray(mp.validate(states[successes], context=context), dtype=bool)
    valid[successes[~hover_clear]] = False
    diagnostics["hover_collision_rejected"] = int(np.count_nonzero(~hover_clear))
    successes = np.flatnonzero(valid)
    if not len(successes):
        failure_evidence("place_hover_start")
        return None, diagnostics
    opened = np.array([profile["gripper"]["open"][name] for name in fingers])
    segment_starts = []
    segment_goals = []
    owners = []
    for i in successes:
        descent = paths[i]
        released = descent[-1].copy()
        released[finger_ids] = opened
        # Check descent and opening now; plan retreat from the released state.
        # The solved hover was already checked with the full attachment context.
        chain = np.vstack((descent, released))
        segment_starts.extend(chain[:-1])
        segment_goals.extend(chain[1:])
        owners.extend([int(i)] * (len(chain) - 1))
    clear = timing.call(
        "place_robot_contact_motion_batch",
        mp.validate_motions,
        np.asarray(segment_starts),
        np.asarray(segment_goals),
        context=robot_context,
        check_starts=False,
        batch_size=len(segment_starts),
    )
    # Retain payload-versus-non-support obstacle checks over every segment.
    payload_clear = mp.validate_motions(
        np.asarray(segment_starts),
        np.asarray(segment_goals),
        context=payload_contact_context,
        check_starts=False,
    )
    if support_plane is None:
        is_opening = np.any(np.asarray(segment_starts)[:, finger_ids] != np.asarray(segment_goals)[:, finger_ids], axis=1)
        diagnostics["threading_segment_failures"] = {
            phase: {kind: int(np.sum(mask & ~np.asarray(free)))
                    for kind, free in (("robot", clear), ("loaded", payload_clear))}
            for phase, mask in (("descent", ~is_opening), ("release", is_opening))
        }
    clear = np.asarray(clear) & np.asarray(payload_clear)
    for owner, free in zip(owners, clear):
        if not free:
            valid[owner] = False
    diagnostics.update(
        contact_collision_policy=("robot checked; payload may contact destination plane" if support_plane is not None
                                  else "full robot and payload checked against all observed obstacles"),
        contact_motion_segments=len(owners),
        contact_collision_rejected=int(sum(not valid[i] for i in successes)),
    )
    successes = np.flatnonzero(valid)
    if not len(successes):
        failure_evidence(
            "place_contact_segment_endpoint",
            robot_context,
            np.asarray(segment_goals)[np.flatnonzero(~np.asarray(clear))[0]],
            attachment=None,
        )
        diagnostics["robot_contact_collision_failed"] = True
        return None, diagnostics
    if shelf:
        # Retreat through the front instead of lifting the open hand into the
        # overhead panel. The front is accessible from the side facing the robot.
        outward = np.asarray(diagnostics.get("shelf_outward_root", -np.median(target_points, axis=0)))
        outward -= up * (outward @ up)
        outward /= max(np.linalg.norm(outward), 1.e-9)
        side = np.cross(up, outward)
        angles = np.deg2rad([0, -15, 15, -30, 30, -45, 45])
        directions = np.cos(angles)[:, None] * outward + np.sin(angles)[:, None] * side
        directions += 0.035 * up
        directions /= np.linalg.norm(directions, axis=1)[:, None]
    else:
        directions = upward_cone_directions(snapshot.T_world_root[:3, :3])
    # Batch up to eight transit goals per tabletop site.
    per_site = 8
    costs = np.linalg.norm(states[:, arm] - q[arm], axis=1)
    shortlisted = []
    site_ids = np.array([sample.get("site_index", 0) for sample in samples])
    for site in np.unique(site_ids[source[successes]]):
        rows = successes[site_ids[source[successes]] == site]
        ranked = sorted(rows, key=lambda row: (
            abs(samples[source[row]]["release_tilt_deg"]) if stack else 0, costs[row]))
        shortlisted.extend(ranked[:per_site])
    if tall_shelf_payload and len(shortlisted) > 48:
        # Keep a representative branch from each site before adding secondary
        # branches. Nearby renditions of an identical insertion need no RRTC.
        by_site = {}
        for row in shortlisted:
            by_site.setdefault(site_ids[source[row]], []).append(row)
        shortlisted = [rows[j] for j in range(per_site) for rows in by_site.values() if j < len(rows)][:48]
    states, source = states[shortlisted], source[shortlisted]
    paths = [paths[i] for i in shortlisted]
    if shelf:
        # Start from each constrained hover and solve the held entry stroke in
        # reverse through the opening. Transit ends outside the recess.
        entry_distance = retreat_m
        entry_steps = max(1, int(np.ceil(entry_distance / motion["track_spacing_m"])))
        headings = directions if entry_aligned_gap is not None else directions[[0, 3, 4]]
        goals = np.concatenate([translation_tracks(pose, headings, entry_distance, entry_steps)
                                for pose in mp.eefk(states)])
        repeated = np.repeat(states, len(headings), axis=0)
        tracked = timing.call(
            "shelf_entry_track", mp.ik_track, goals, repeated, context=context,
            num_retries=1, batch_size=len(goals))
        entries = [(int(index[0]) // len(headings), path[::-1].copy())
                   for index, path in zip(tracked.valid_indices, tracked.valid_trajectories)]
        diagnostics["shelf_entry_paths"] = len(entries)
        if not entries:
            return None, dict(diagnostics, reason="no_clear_shelf_insertion")
        paths = [np.vstack((entry, paths[i][1:])) for i, entry in entries]
        source = np.asarray([source[i] for i, _ in entries])
        states = np.asarray([path[0] for path in paths])
    diagnostics["planning_goal_count"] = len(states)
    planned = timing.call(
        "place_batch_rrtc",
        mp.plan_trajectory,
        q,
        states,
        time_limit=1.0,
        context=context,
        lock_joints=fingers,
        config_path=config_path,
        batch_size=len(states),
    )
    diagnostics["planned_paths"] = len(planned.trajectories)
    from collections import Counter

    diagnostics["plan_status_counts"] = dict(Counter(planned.statuses))
    if not planned.trajectories:
        failure_evidence("place_transit_start")
        return None, diagnostics
    lengths = {
        i: float(
            np.linalg.norm(np.diff(path[:, arm], axis=0), axis=1).sum()
            + np.linalg.norm(np.diff(paths[goal][:, arm], axis=0), axis=1).sum()
        )
        for i, (goal, path) in enumerate(zip(planned.goal_indices, planned.trajectories))
    }
    initial_eef = payload["T_root_eef"]
    # Retain observed shelf geometry or propagate held points through occlusion.
    cluster = payload["cluster_points"] if shelf else payload["object_points"]
    if not len(cluster):
        cluster = payload["object_points"]
    local = (cluster - initial_eef[:3, 3]) @ initial_eef[:3, :3]

    def prepare_retreat(selected):
        goal = int(planned.goal_indices[selected])
        target_id = int(source[goal])
        release_q = paths[goal][-1].copy()
        release_q[finger_ids] = opened
        release_eef = mp.eefk(release_q[None])[0]
        placed = local @ release_eef[:3, :3].T + release_eef[:3, 3]
        ctx = _release_context(mp, payload_environment, robot_context, placed, release_q, point_radius)
        return release_q, ctx, (goal, target_id, release_q, release_eef, placed)

    order = sorted(lengths, key=lambda index: (
        abs(samples[source[planned.goal_indices[index]]]["release_tilt_deg"]) if stack else 0,
        lengths[index]))
    endpoint_bounds = None
    if shelf:
        # A tracked endpoint saturated at a joint stop can round outside the
        # native transit bounds in the next observation. Select a validated
        # alternate track with modest tracking and float-conversion headroom.
        lower, upper = mp.limits[arm].T
        endpoint_bounds = (arm, lower + 0.001, upper - 0.001)
    retreat_directions = directions
    if "withdraw_direction" in diagnostics:
        outward = np.asarray(diagnostics["withdraw_direction"])
        retreat_directions = np.array([outward, outward + up * .15, outward + up * .30])
        retreat_directions /= np.linalg.norm(retreat_directions, axis=1)[:, None]
    elif not shelf and gripper_vertices is not None:
        backward_eef = -eef_gripper[:3, 2]

        def retreat_directions(release_pose):
            return np.vstack((release_pose[:3, :3] @ backward_eef, directions))

    chosen, retreat_info = select_exit(
        mp, order, prepare_retreat, retreat_directions, retreat_m,
        motion["track_spacing_m"], width=4, timing=timing, label="place_retreat_track",
        endpoint_bounds=endpoint_bounds)
    diagnostics["retreat_batches"] = retreat_info["batches"]
    diagnostics["retreat_limit_rejections"] = retreat_info.get("endpoint_limit_rejections", 0)
    if chosen is None:
        return None, dict(diagnostics, reason="no_complete_place_retreat_path", last_retreat_failure=retreat_info)
    selected, retreat, _, (goal, target_id, release_q, release_eef, placed) = chosen
    if directory is not None:
        save_arrays(directory / f"release_prediction_{target_id}.npz",
                    cluster_initial=cluster, cluster_placed=placed, environment=environment,
                    initial_eef=initial_eef, release_eef=release_eef)
    final_joints = retreat[-1].copy()
    diagnostics.update(
        selected_candidate=target_id,
        transit_descent_length_rad=lengths[selected],
        complete_paths_found=1,
        contact_descent_m=float(gaps[target_id]),
        selected_sample=samples[target_id],
        retreat_direction_count=retreat_info.get("direction_count", 0),
        retreat_seed_batches=retreat_info.get("seed_batches", []),
        retreat_direction_root=retreat_info.get("direction_root"),
        selection="first_feasible_retreat_in_batched_cost_windows",
    )
    if directory is not None:
        save_arrays(
            directory / "placement.npz",
            raw=raw,
            environment=environment,
            object_points=object_points,
            contact=contact,
            hover=hover,
            transit=planned.trajectories[selected],
            descent=paths[goal],
            retract=retreat,
            released=release_q.copy(),
            T_root_eef=snapshot.T_root_eef,
            **attachment,
        )
    return dict(
        transit=planned.trajectories[selected],
        descent=paths[goal],
        retract=retreat,
        final_joints=final_joints,
        attachment=attachment,
        released=release_q.copy(),
        release_eef=release_eef,
        final_eef=mp.eefk(retreat[-1:])[0],
        transit_context=context,
        contact_context=robot_context,
        contact_payload_context=payload_contact_context,
        transit_collision_source=collision_source,
        contact_collision_source=dict(collision_source, attachment=None),
    ), diagnostics
