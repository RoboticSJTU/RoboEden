"""Support-surface placement from current observations and a held-object estimate."""

from pathlib import Path
import tomllib
import numpy as np
from .timing import Timings
from .diagnostics import diagnose_collision, save_arrays
from .placement import placement_candidates


def plan_empty_retreat(
    robot, start, scene, *, lift_m, motion, up, point_radius, query_radius_range, directory=None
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
    targets = np.repeat(mp.eefk(start[None]), steps, axis=0)
    targets[:, :3, 3] += np.linspace(0, lift_m, steps + 1)[1:, None] * up
    track = mp.ik_track(targets[None], start, num_retries=12, context=context)
    path = track.valid_trajectories[0] if len(track.valid_trajectories) else None
    if directory is not None:
        save_arrays(
            directory,
            before_robot_filter=scene,
            filtered=filtered,
            start=start,
            targets=targets,
            path=np.empty((0, len(start))) if path is None else path,
        )
    return path, dict(failures=track.failure_reasons.tolist(), environment_points=len(filtered))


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
    max_release_raise_m=0.02,
    retreat_m=0.12,
    pose_sampling=None,
    debug=False,
):
    """Plan transit, descent, release and retreat before execution.

    Payload contact is allowed only with the destination plane. Each contact pose
    keeps its closest feasible IK branch; each site retains up to two safe orientations.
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
    with timing.measure("place_support_geometry"):
        geometry_options = dict(
            support_normal=payload.get("support_normal", up),
            target_points=target_points,
            max_release_raise_m=max_release_raise_m,
            pose_sampling=pose_sampling,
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
                environment,
                object_points,
                snapshot.T_root_eef,
                attachment,
                up,
                point_radius,
                **geometry_options,
            )
        except ValueError as error:
            if str(error) not in (
                "table_plane_not_found",
                "no_observed_table_site",
                "release_height_exceeds_allowance",
                "support_geometry_degenerate",
            ):
                raise
            return None, dict(reason=str(error))
    diagnostics["payload_evidence"] = evidence
    samples = diagnostics.pop("samples")
    diagnostics["vamp_environments"] = [
        dict(stage="place", **base_environment.metrics),
        dict(stage="place_payload", **payload_environment.metrics),
    ]
    normal = np.array(diagnostics["table_plane"][:3])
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
    plane = np.asarray(diagnostics["table_plane"])
    obstacle_points = environment[np.abs(environment @ plane[:3] + plane[3]) > point_radius + 0.004]
    payload_contact_context = mp.prepare_context(
        pointcloud=obstacle_points,
        point_radius=point_radius,
        query_radius_range=payload_environment.query_radius_range,
        attachment=attachment,
    )
    ik = timing.call(
        "place_batch_ik",
        mp.ik,
        contact,
        gripper=dict(zip(fingers, q[finger_ids])),
        reference_joints=q,
        num_retries=8,
        num_solutions=None,
        context=robot_context,
        solver_options={"pos_tolerance": 0.001, "rot_tolerance": 0.01},
        batch_size=len(contact),
    )
    # Filter payload collisions before selecting a branch, so an invalid
    # nearest solution cannot conceal another feasible contact branch.
    contact_clear = (np.asarray(mp.validate(ik.valid_solutions, context=payload_contact_context), dtype=bool)
                     if len(ik.valid_solutions) else np.empty(0, dtype=bool))
    diagnostics["contact_endpoint_payload_rejected"] = int(np.count_nonzero(~contact_clear))
    chosen = []
    for target in np.unique(ik.valid_indices[:, 0]):
        rows = np.flatnonzero((ik.valid_indices[:, 0] == target) & contact_clear)
        if not len(rows):
            continue
        chosen.append(rows[np.argmin(np.linalg.norm(ik.valid_solutions[rows][:, arm] - q[arm], axis=1))])
    diagnostics["ik_targets"] = len(contact)
    diagnostics["ik_feasible_targets"] = len(chosen)
    if not chosen:
        failure_evidence("place_contact_start", robot_context, attachment=None)
        return None, diagnostics
    states = ik.valid_solutions[chosen]
    source = ik.valid_indices[chosen, 0]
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
    clear = np.asarray(clear) & np.asarray(payload_clear)
    for owner, free in zip(owners, clear):
        if not free:
            valid[owner] = False
    diagnostics.update(
        contact_collision_policy="robot checked; payload may contact destination plane",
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
    # Keep at most two nearest safe orientations per sampled site.
    costs = np.linalg.norm(states[:, arm] - q[arm], axis=1)
    shortlisted = []
    site_ids = np.array([sample.get("site_index", 0) for sample in samples])
    for site in np.unique(site_ids[source[successes]]):
        rows = successes[site_ids[source[successes]] == site]
        shortlisted.extend(rows[np.argsort(costs[rows], kind="stable")[:2]])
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
    # Test the release scene for each complete placement, cheapest path first.
    for selected in sorted(lengths, key=lengths.get):
        goal = int(planned.goal_indices[selected])
        target_id = int(source[goal])
        release_q = paths[goal][-1].copy()
        release_q[finger_ids] = opened
        release_eef = mp.eefk(release_q[None])[0]
        initial_eef = payload["T_root_eef"]
        cluster = payload["cluster_points"]
        local = (cluster - initial_eef[:3, 3]) @ initial_eef[:3, :3]
        placed = local @ release_eef[:3, :3].T + release_eef[:3, 3]
        release_scene = np.vstack((environment, placed))
        retreat, retreat_info = plan_empty_retreat(
            robot,
            release_q,
            release_scene,
            lift_m=retreat_m,
            motion=motion,
            up=up,
            point_radius=point_radius,
            query_radius_range=payload_environment.query_radius_range,
            directory=None if directory is None else directory / f"release_environment_{target_id}.npz",
        )
        if directory is not None:
            save_arrays(
                directory / f"release_prediction_{target_id}.npz",
                cluster_initial=cluster,
                cluster_placed=placed,
                environment=environment,
                initial_eef=initial_eef,
                release_eef=release_eef,
            )
        if retreat is not None:
            break
        diagnostics["last_retreat_failure"] = retreat_info
    else:
        return None, dict(diagnostics, reason="no_complete_place_retreat_path")
    diagnostics.update(
        selected_candidate=target_id,
        transit_descent_length_rad=lengths[selected],
        complete_paths_found=1,
        contact_descent_m=float(gaps[target_id]),
        selected_sample=samples[target_id],
        selection="first_feasible_retreat_in_transit_descent_cost_order",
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
            T_root_eef=snapshot.T_root_eef,
            **attachment,
        )
    return dict(
        transit=planned.trajectories[selected],
        descent=paths[goal],
        retract=retreat,
        attachment=attachment,
        release_eef=release_eef,
        final_eef=mp.eefk(retreat[-1:])[0],
        transit_context=context,
        contact_context=robot_context,
        contact_payload_context=payload_contact_context,
        transit_collision_source=collision_source,
        contact_collision_source=dict(collision_source, attachment=None),
    ), diagnostics
