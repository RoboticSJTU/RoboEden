"""Best-effort planning evidence; diagnostic failures do not block an action."""

import sys
import numpy as np


def save_arrays(path, **arrays):
    """Save optional geometry evidence; report storage errors without changing execution."""
    try:
        np.savez_compressed(path, **arrays)
    except OSError as error:
        print(f"Diagnostic write failed ({path}): {error}", file=sys.stderr)


def diagnose_collision(
    mp,
    *,
    phase,
    context,
    pointcloud,
    point_radius,
    source_q,
    current_q,
    source_observation_id=None,
    attachment=None,
    source_attachment=None,
    target_points=None,
    attachment_reference_q=None,
    query_radius_range=None,
):
    """Record evidence for one failed state without replacing its error.

    Points are root-frame metres; q follows model joint order. source_q=None
    denotes fused geometry. attachment_reference_q anchors the payload.
    Filter overlaps are evidence, not exact collision pairs.
    """
    report = dict(
        phase=phase, source_observation_id=source_observation_id, classification="unknown", errors=[]
    )

    def attempt(label, fn):
        try:
            return fn()
        except Exception as error:
            report["errors"].append(dict(check=label, error=type(error).__name__, detail=str(error)))
            return None

    def run():
        points = np.asarray(pointcloud, dtype=np.float32).reshape(-1, 3)
        q = np.asarray(current_q)
        report.update(
            point_count=len(points),
            point_radius_m=float(point_radius),
            source_q=None if source_q is None else np.asarray(source_q).tolist(),
            current_q=q.tolist(),
            filter_extra_margin_m=getattr(mp, "self_filter_extra_margin_m", None),
        )

        def overlap(state, payload):
            body_keep = np.asarray(
                mp.filter_self_from_pointcloud(points, state, point_radius=point_radius, return_indices=True),
                dtype=int,
            )
            body = np.ones(len(points), bool)
            body[body_keep] = False
            added = np.zeros(len(points), bool)
            if payload is not None:
                keep = np.asarray(
                    mp.filter_self_from_pointcloud(
                        points, state, attachment=payload, point_radius=point_radius, return_indices=True
                    ),
                    dtype=int,
                )
                added[:] = True
                added[keep] = False
                added[body] = False

            def summary(mask):
                ids = np.flatnonzero(mask)
                return dict(count=len(ids), index_sample=ids[:16].tolist())

            return dict(
                body=summary(body),
                attachment_excluding_body=summary(added),
                semantics="expanded_filter_overlap_not_collision_pairs",
            )

        if source_q is not None:
            report["source_filter_check"] = attempt(
                "source_filter", lambda: overlap(source_q, source_attachment)
            )
        else:
            report["source_filter_check"] = None
        report["current_overlap"] = attempt("current_overlap", lambda: overlap(q, attachment))
        checks = {}
        checks["actual_context_valid"] = attempt(
            "actual_context", lambda: bool(mp.validate(q, context=context))
        )
        checks["body_with_cloud_valid"] = attempt(
            "body_with_cloud",
            lambda: bool(
                mp.validate(
                    q, pointcloud=points, point_radius=point_radius, query_radius_range=query_radius_range
                )
            ),
        )
        checks["body_without_cloud_valid"] = attempt(
            "body_without_cloud",
            lambda: bool(mp.validate(q, pointcloud=np.empty((0, 3)), point_radius=point_radius)),
        )
        report["state_checks"] = checks
        current = report.get("current_overlap")
        if current and current["body"]["count"]:
            report["classification"] = "body_overlap"
        elif current and current["attachment_excluding_body"]["count"]:
            report["classification"] = "attachment_overlap"
        elif checks["body_with_cloud_valid"] is False and checks["body_without_cloud_valid"] is True:
            report["classification"] = "external_obstacle_evidence"
        report["classification_scope"] = "representative_state_evidence; not failed-motion attribution"
        if attachment is not None:

            def geometry():
                balls = np.asarray(attachment["spheres"])
                reference = q if attachment_reference_q is None else np.asarray(attachment_reference_q)
                transform = mp.eefk(reference[None])[0] @ attachment["T_eef_object"]
                centers = balls[:, :3] @ transform[:3, :3].T + transform[:3, 3]
                low = (centers - balls[:, 3, None]).min(axis=0)
                high = (centers + balls[:, 3, None]).max(axis=0)
                summary = dict(
                    sphere_count=len(balls),
                    bounds_root_m=[low.tolist(), high.tolist()],
                    extent_root_m=(high - low).tolist(),
                    reference_q=reference.tolist(),
                )
                target = np.asarray([] if target_points is None else target_points).reshape(-1, 3)
                summary["target_point_count"] = len(target)
                if len(target):
                    tlo, thi = target.min(axis=0), target.max(axis=0)
                    summary.update(
                        target_extent_root_m=(thi - tlo).tolist(),
                        target_bounds_root_m=[tlo.tolist(), thi.tolist()],
                    )
                return summary

            report["attachment_geometry"] = attempt("attachment_geometry", geometry)

    attempt("diagnostic_inputs", run)
    return report
