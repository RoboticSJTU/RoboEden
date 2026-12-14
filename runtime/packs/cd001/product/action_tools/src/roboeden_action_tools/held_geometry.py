"""Refine held geometry when observable; otherwise preserve propagated grasp memory."""

from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree
from roboeden_pointcloud import filter_outliers, OutlierOptions
from .diagnostics import save_arrays


def _retained_prior(points, cluster, snapshot):
    """Retain bounded occluded estimates, but discard depth-visible free space.

    This is not surface completion: retained points remain explicitly estimated.
    A detached or grossly wrong old model cannot expand the local observed bounds.
    """
    points = np.asarray(points)
    inside = np.all((points >= cluster.min(axis=0) - .025)
                    & (points <= cluster.max(axis=0) + .025), axis=1)
    for frame in snapshot.images.values():
        T = np.linalg.inv(frame.T_world_camera) @ snapshot.T_world_root
        camera = points @ T[:3, :3].T + T[:3, 3]
        ids = np.flatnonzero(inside & (camera[:, 2] > 0))
        uv = camera[ids] @ frame.K.T
        pixels = np.rint(uv[:, :2] / uv[:, 2, None] - frame.pixel_center_offset).astype(int)
        h, w = frame.depth.shape
        valid = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
        ids, pixels = ids[valid], pixels[valid]
        depth = frame.depth[pixels[:, 1], pixels[:, 0]]
        free = np.isfinite(depth) & (depth > 0) & (depth - camera[ids, 2] > .015)
        inside[ids[free]] = False
    return points[inside]


def refine_payload(robot, snapshot, environment, payload, *, config_path, directory=None):
    """Use a payload propagated by SceneMemory.payload at this measured EEF pose.

    Missing or ambiguous current depth is not missing held-object memory. Keep
    the grasp-time geometry/attachment in that case, without claiming fresh
    observation or secure holding. Release/reset invalidation belongs to memory.
    """
    pose = snapshot.T_root_eef
    remembered = payload["object_points"]
    cloud = environment.pointcloud
    # Search around the measured gripper, not the remembered object's AABB.
    radius = float(np.clip(np.max(np.linalg.norm(remembered - pose[:3, 3], axis=1)) + .06, .20, .40))
    local = cloud[np.linalg.norm(cloud - pose[:3, 3], axis=1) <= radius]
    labels = filter_outliers(local, options=OutlierOptions(remove_clusters=False)).labels
    groups = [local[labels == label] for label in np.unique(labels)]
    # The grasped surface must approach the finger workspace; large remote/table
    # components or components cut by the search boundary are not attachments.
    eligible = [p for p in groups if len(p) >= 8
                and np.min(np.linalg.norm(p - pose[:3, 3], axis=1)) <= .10
                and np.max(np.linalg.norm(p - pose[:3, 3], axis=1)) < radius - .01]
    reference = cKDTree(remembered)
    def score(points):
        return (float(np.min(np.linalg.norm(points - pose[:3, 3], axis=1)))
                + .25 * float(np.median(reference.query(points)[0])))
    eligible.sort(key=score)
    reason = "ok" if eligible else "held_geometry_unavailable"
    if len(eligible) > 1 and len(eligible[1]) >= .3 * len(eligible[0]) and score(eligible[1]) <= score(eligible[0]) + .015:
        reason = "held_geometry_ambiguous"
    diagnostics = dict(reason=reason, geometry_source="local_depth_cluster" if reason == "ok" else "unconfirmed",
                       local_points=len(local), clusters=len(groups), eligible_clusters=len(eligible),
                       search_radius_m=radius, rebuilt=False)
    if reason != "ok":
        # Do not choose an arbitrary nearby cluster or discard valid grasp memory.
        # No observed rows have been associated: later measured-state attachment
        # self-filtering, not this fallback, removes duplicate payload geometry.
        diagnostics.update(
            reason="ok", observation_reason=reason,
            geometry_source="propagated_grasp_memory", holding_confirmation=False,
        )
        result = dict(
            payload, T_root_eef=pose, cluster_points=np.empty((0, 3)),
            evidence=dict(payload["evidence"], geometry="propagated_grasp_memory"),
        )
        if directory is not None:
            save_arrays(directory / "payload_estimate.npz", remembered=remembered,
                        support_points=payload["support_points"], measured_eef=pose,
                        spheres=payload["attachment"]["spheres"],
                        T_eef_object=payload["attachment"]["T_eef_object"])
        return result, diagnostics
    cluster = eligible[0]
    # Fingers can split a tall payload into disconnected depth components.
    # Associate the other components with the propagated grasp cloud before
    # allowing one partial view to replace the measured support extent.
    matched = [cluster]
    for group in groups:
        if group is cluster or len(group) < 8:
            continue
        distances = reference.query(group)[0]
        if np.quantile(distances, .9) <= .025:
            matched.append(group)
    cluster = np.unique(np.vstack(matched), axis=0)
    normal = payload.get("support_normal", np.array([0., 0., 1.]))
    old_heights = remembered @ normal
    observed_heights = cluster @ normal
    partial_bottom = observed_heights.min() > old_heights.min() + .025
    prior = _retained_prior(payload["support_points"], cluster, snapshot)
    if partial_bottom:
        # A missing component cannot establish a higher bottom. Preserve the
        # grasp-time measured geometry for release height and transit clearance.
        prior = np.vstack((prior, remembered))
    diagnostics.update(matched_clusters=len(matched),
                       partial_bottom=bool(partial_bottom),
                       measured_extent_along_normal_m=float(np.ptp(old_heights)),
                       observed_extent_along_normal_m=float(np.ptp(observed_heights)))
    extent = np.unique(np.vstack((cluster, prior)), axis=0)
    attachment = robot.points_to_attachment(
        extent, context=replace(snapshot, T_root_eef=pose), config_path=config_path)
    result = dict(payload, T_root_eef=pose, object_points=cluster, support_points=extent,
                  attachment=attachment, cluster_points=cluster,
                  evidence=dict(payload["evidence"], geometry="local_depth_cluster_with_bounded_prior",
                                holding="observed_near_gripper_not_force_verified"))
    diagnostics.update(cluster_points=len(cluster), retained_prior_points=len(prior), rebuilt=True)
    if directory is not None:
        save_arrays(directory / "payload_refinement.npz", body_filtered=cloud, local=local,
                    labels=labels, cluster=cluster, remembered=remembered, retained_prior=prior,
                    theoretical_eef=pose, after_spheres=attachment["spheres"],
                    after_T_eef_object=attachment["T_eef_object"])
    return result, diagnostics
