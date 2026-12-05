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
        stroke_normal = normal[source[active]] if np.ndim(normal) == 2 else normal
        target[:, :3, 3] += stroke_normal * gaps[source[active], None] * fraction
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
    annular=False,
    preferred_site=None,
    opening_candidates=None,
    retreat_directions_root=None,
    debug=False,
):
    """Plan transit, descent, release and retreat before execution.

    Payload contact is allowed only with the destination plane. Each contact pose
    keeps its closest feasible IK branch; table sites retain up to eight safe orientations.
    """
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
    if opening_candidates is not None:
        contact, gaps, diagnostics = opening_candidates
        normal = np.asarray(diagnostics.pop("approach_directions_root", up))
    else:
        with timing.measure("place_support_geometry"):
            geometry_options = dict(
                support_normal=payload.get("support_normal", up),
                target_points=target_points,
                pose_sampling=pose_sampling,
                center_on_support=center_on_support,
                annular=annular,
                preferred_site=preferred_site,
                rim_center=payload.get("rim_center"),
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
                contact, gaps, diagnostics = placement_candidates(
                    environment, object_points, snapshot.T_root_eef, attachment,
                    up, point_radius, **geometry_options,
                )
            except ValueError as error:
                if str(error) not in (
                    "table_plane_not_found",
                    "annular_rim_not_observed",
                    "no_observed_table_site",
                    "release_height_exceeds_allowance",
                    "support_geometry_degenerate",
                    "centered_placement_requires_target_support",
                ):
                    raise
                return None, dict(reason=str(error))
        normal = np.array(diagnostics["table_plane"][:3])
    diagnostics["payload_evidence"] = evidence
    samples = diagnostics.pop("samples")
    diagnostics["vamp_environments"] = [
        dict(stage="place", **base_environment.metrics),
        dict(stage="place_payload", **payload_environment.metrics),
    ]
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
    # The contact endpoint is more constrained than hover, but its payload may
    # legitimately touch the support plane. Check the robot against the full
    # scene and the payload against non-support obstacles, exactly as for the
    # descent; do not reject contact using the transit attachment context.
    with timing.measure("place_robot_only_context"):
        robot_context = mp.fork_context(context, attachment=None)
    if opening_candidates is not None:
        # During insertion the container remains an obstacle for the entire assembly.
        payload_contact_context = context
    else:
        plane = np.asarray(diagnostics["table_plane"])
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
    diagnostics["robot_segment_rejections"] = int(np.count_nonzero(~np.asarray(clear)))
    diagnostics["payload_segment_rejections"] = int(np.count_nonzero(~np.asarray(payload_clear)))
    diagnostics["gripper_open_rejections"] = int(np.count_nonzero(
        (~np.asarray(clear) | ~np.asarray(payload_clear)) &
        np.any(np.asarray(segment_starts)[:, finger_ids] != np.asarray(segment_goals)[:, finger_ids], axis=1)))
    clear = np.asarray(clear) & np.asarray(payload_clear)
    for owner, free in zip(owners, clear):
        if not free:
            valid[owner] = False
    diagnostics.update(
        contact_collision_policy=("full robot and payload versus observed scene" if opening_candidates is not None
                                  else "robot checked; payload may contact destination plane"),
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
    # Batch up to eight transit goals per tabletop site.
    per_site = 8
    costs = np.linalg.norm(states[:, arm] - q[arm], axis=1)
    shortlisted = []
    site_ids = np.array([sample.get("site_index", 0) for sample in samples])
    for site in np.unique(site_ids[source[successes]]):
        rows = successes[site_ids[source[successes]] == site]
        order = np.argsort(costs[rows], kind="stable")
        if annular or samples[source[rows[0]]].get("orientation") == "downward":
            twist = np.array([abs((samples[source[i]]["yaw_deg"] + 180) % 360 - 180) for i in rows])
            order = np.lexsort((costs[rows], twist))
        shortlisted.extend(rows[order[:per_site]])
    states, source = states[shortlisted], source[shortlisted]
    paths = [paths[i] for i in shortlisted]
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
    directions = (upward_cone_directions(snapshot.T_world_root[:3, :3])
                  if retreat_directions_root is None else np.asarray(retreat_directions_root, float))
    if (directions.ndim != 2 or directions.shape[1:] != (3,) or not len(directions)
            or not np.allclose(np.linalg.norm(directions, axis=1), 1.0)):
        raise ValueError("Expected unit retreat directions in robot-root coordinates")
    initial_eef = payload["T_root_eef"]
    cluster = payload["cluster_points"]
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

    ordered = sorted(lengths, key=lengths.get)
    if opening_candidates is not None:
        def release_order(i):
            sample = samples[source[planned.goal_indices[i]]]
            measured = sample.get("orientation") == "downward"
            twist = abs((sample["yaw_deg"] + 180) % 360 - 180) if measured else 0
            return (not measured, sample.get("clearance_m", 0.0), twist)
        ordered.sort(key=release_order)
    if preferred_site is not None:
        ordered.sort(key=lambda i: samples[source[planned.goal_indices[i]]]["preferred_distance_m"])
    if annular:
        def release_twist(i):
            sample = samples[source[planned.goal_indices[i]]]
            return abs((sample["yaw_deg"] + 180) % 360 - 180)
        ordered.sort(key=release_twist)
    chosen, retreat_info = select_exit(
        mp, ordered, prepare_retreat, directions, retreat_m,
        motion["track_spacing_m"], width=4, timing=timing, label="place_retreat_track")
    diagnostics["retreat_batches"] = retreat_info["batches"]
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
        retreat_direction_count=len(directions),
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
