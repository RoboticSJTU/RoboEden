"""Reassociate a boxed, elongated held object after rotation within the gripper."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from roboeden_pointcloud import fit_support_plane

from .box_perception import box_points
from .diagnostics import save_arrays


class BoxAssociationError(ValueError):
    """Current boxed depth does not support association with the remembered payload."""


def register_elongated(prior, observed):
    """Fit a rigid grasp-time surface to a later observation from a different view."""
    source = prior - prior.mean(axis=0)
    target = observed - observed.mean(axis=0)
    _, spread, old_axes = np.linalg.svd(source, full_matrices=False)
    _, _, new_axes = np.linalg.svd(target, full_matrices=False)
    if spread[0] < 1.7 * spread[1]:
        raise BoxAssociationError("boxed_payload_axis_ambiguous")
    old_length = np.ptp(source @ old_axes[0])
    new_length = np.ptp(target @ new_axes[0])
    if not .80 < new_length / old_length < 1.2:
        raise BoxAssociationError("boxed_payload_span_mismatch")
    tree = cKDTree(observed)
    best = None
    for sign in (1, -1):
        axis = sign * new_axes[0]
        base, _ = Rotation.align_vectors(axis[None], old_axes[:1])
        for roll in (0, 90, 180, 270):
            rotation = (Rotation.from_rotvec(np.deg2rad(roll)*axis) * base).as_matrix()
            translation = observed.mean(axis=0) - rotation @ prior.mean(axis=0)
            for _ in range(10):
                predicted = prior @ rotation.T + translation
                distances, nearest = tree.query(predicted)
                keep = distances <= np.quantile(distances, .85)
                src, dst = prior[keep], observed[nearest[keep]]
                cov = (src-src.mean(axis=0)).T @ (dst-dst.mean(axis=0))
                u, _, vt = np.linalg.svd(cov)
                corr = np.eye(3)
                corr[-1,-1] = np.linalg.det(vt.T @ u.T)
                rotation = vt.T @ corr @ u.T
                translation = dst.mean(axis=0) - rotation @ src.mean(axis=0)
            warped = prior @ rotation.T + translation
            distances = np.r_[tree.query(warped)[0], cKDTree(warped).query(observed)[0]]
            score = np.quantile(distances, .85)
            if best is None or score < best[0]:
                best = score, rotation, translation
    if best[0] > .024:
        raise BoxAssociationError("boxed_payload_correspondence_unverified")
    return best


def refine_boxed_payload(robot, snapshot, environment, payload, hints, *, config_path, directory):
    cloud = environment.pointcloud
    boxes = {h.camera_id:h.bbox_xyxy for h in hints}
    rows, _ = box_points(snapshot, cloud, boxes, camera_ids=boxes.keys())
    eef = snapshot.T_root_eef[:3, 3]
    remembered = payload["object_points"]
    reach = np.max(np.linalg.norm(remembered-eef, axis=1)) + .07
    observed = cloud[rows[np.linalg.norm(cloud[rows]-eef, axis=1) < reach]]
    if len(observed) < 24:
        raise BoxAssociationError("boxed_payload_depth_insufficient")
    up = snapshot.T_world_root[2,:3]
    plane = fit_support_plane(observed, gravity_axis=up, distance_tolerance=.003)
    if (plane is not None and len(plane.inlier_indices) > .20*len(observed)
            and eef @ plane.plane[:3]+plane.plane[3] > .06):
        observed = observed[observed @ plane.plane[:3]+plane.plane[3] > .003]
    if len(observed) < 24 or np.min(np.linalg.norm(observed-eef, axis=1)) > .09:
        raise BoxAssociationError("boxed_payload_not_near_gripper")
    score, rotation, translation = register_elongated(remembered, observed)
    prior = payload["support_points"] @ rotation.T + translation
    extent = np.unique(np.vstack((prior, observed)), axis=0)
    attachment = robot.points_to_attachment(extent, context=snapshot, config_path=config_path)
    normal = rotation @ payload["support_normal"]
    if directory is not None:
        save_arrays(directory/"boxed_payload.npz", cluster=observed, retained_prior=prior,
                    theoretical_eef=snapshot.T_root_eef, after_spheres=attachment["spheres"],
                    after_T_eef_object=attachment["T_eef_object"], support_normal=normal)
    diagnostics = dict(geometry_source="boxed_rgbd_rigid_registration", points=len(observed),
                       bidirectional_85pct_residual_m=score, support_normal=normal.tolist())
    return dict(payload, object_points=observed, support_points=extent, cluster_points=observed,
                attachment=attachment, T_root_eef=snapshot.T_root_eef, support_normal=normal,
                evidence=dict(holding="observed_near_gripper", geometry="boxed_rigid_registration")), diagnostics
