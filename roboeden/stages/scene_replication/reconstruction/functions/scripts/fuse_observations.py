#!/usr/bin/env python3
"""Metric multi-view SAM-mask RGB-D observations, camera poses from authorized recorded FK.
No generated model is read. Original masks remain unchanged for silhouette evaluation.
"""

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from scipy.spatial import cKDTree
from replication_runtime import read_config

CFG = {}


def resolve(path, base):
    p = Path(path)
    return p if p.is_absolute() else base / p


def backproject(dep, mask, invK, T, stride=1):
    yy, xx = np.where(mask)
    yy, xx = yy[::stride], xx[::stride]
    z = dep[yy, xx]
    p = np.c_[xx, yy, np.ones(len(z))] @ invK.T * z[:, None]
    return p @ T[:3, :3].T + T[:3, 3], np.c_[xx, yy]


def voxel_fuse(points, colors, frames, voxel=None):
    voxel = CFG["voxel_size_m"] if voxel is None else voxel
    q = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(q, axis=0, return_inverse=True)
    count = np.bincount(inverse)
    fused = np.column_stack(
        [np.bincount(inverse, weights=points[:, i]) / count for i in range(3)]
    )
    rgb = np.column_stack(
        [np.bincount(inverse, weights=colors[:, i]) / count for i in range(3)]
    )
    pairs = np.unique(np.c_[inverse, frames], axis=0)
    support = np.bincount(pairs[:, 0], minlength=len(count))
    keep = np.ones(len(fused), bool)
    if len(fused) > 12:
        ds = cKDTree(fused).query(fused, k=9, workers=4)[0][:, 1:].mean(1)
        med = np.median(ds)
        mad = np.median(abs(ds - med))
        keep = ds <= max(
            CFG["outlier_floor_m"], med + CFG["outlier_mad_multiplier"] * 1.4826 * mad
        )
    return fused[keep], np.clip(rgb[keep], 0, 255).astype(np.uint8), support[keep]


def write_ply(path, xyz, rgb):
    with path.open("w") as f:
        f.write(
            f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        np.savetxt(f, np.c_[xyz, rgb], fmt="%.6f %.6f %.6f %d %d %d")


class MissingSupport(ValueError):
    """Not enough observed background to estimate a support plane."""


def fit_table(points):
    if len(points) < 100:
        raise MissingSupport("Insufficient observed support points")
    rng = np.random.default_rng(41)
    p = points[rng.choice(len(points), min(30000, len(points)), replace=False)]
    best = np.zeros(len(p), bool)
    for _ in range(150):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        reference = -a
        if n @ reference < 0:
            n = -n
        keep = abs(p @ n - n @ a) < CFG["table_inlier_m"]
        if keep.sum() > best.sum():
            best = keep
    if best.sum() < 100:
        raise MissingSupport("No reliable table plane")
    for _ in range(3):
        if best.sum() < 3:
            raise MissingSupport("Insufficient support inliers during refinement")
        c = p[best].mean(0)
        n = np.linalg.svd(p[best] - c, full_matrices=False)[2][-1]
        reference = -c
        if n @ reference < 0:
            n = -n
        d = float(c @ n)
        best = abs(p @ n - d) < CFG["table_inlier_m"]
    if best.sum() < 3:
        raise MissingSupport("Insufficient refined support inliers")
    return dict(
        normal=n.tolist(),
        offset_m=d,
        equation="normal dot world_point = offset_m",
        normal_direction="above tabletop",
        inlier_count=int(best.sum()),
        sample_count=len(p),
        inlier_p95_m=float(np.percentile(abs(p[best] @ n - d), 95)),
        source="Training aligned sensor depth outside object/exclusion masks; RANSAC then SVD",
        requires_visual_support_review=True,
        normal_sign_source="toward first camera; assumes camera above support",
    )


def interactive_plot(out, summary, table):
    import plotly.graph_objects as go

    palette = ["#d14c4c", "#278ca1", "#647281", "#333333"]
    fig = go.Figure()
    groups = []
    for split in ["all", "train", "validation"]:
        for j, (oid, info) in enumerate(summary.items()):
            if split not in info:
                continue
            xyz = np.load(out / info[split]["points_path"])["points_world_m"]
            step = max(1, int(np.ceil(len(xyz) / 8000)))
            show = xyz[::step]
            fig.add_trace(
                go.Scatter3d(
                    x=show[:, 0],
                    y=show[:, 1],
                    z=show[:, 2],
                    mode="markers",
                    name=f"{oid} ({len(show):,} / {len(xyz):,} points)",
                    marker=dict(size=2, color=palette[j % 4], opacity=0.85),
                    visible=split == "all",
                    hovertemplate="world x=%{x:.4f} m<br>world y=%{y:.4f} m<br>world z=%{z:.4f} m<extra>"
                    + oid
                    + "</extra>",
                )
            )
            groups.append(split)
    if table:
        origin = np.array(table["origin_world_m"])
        u = np.array(table["basis_u_world"])
        v = np.array(table["basis_v_world"])
        lo, hi = np.array(table["observed_uv_bounds_m"])
        uv = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        corners = origin + uv[:, 0, None] * u + uv[:, 1, None] * v
        fig.add_trace(
            go.Mesh3d(
                x=corners[:, 0],
                y=corners[:, 1],
                z=corners[:, 2],
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                name="Measured table support",
                color="#c2a47a",
                opacity=0.18,
                hoverinfo="skip",
                showlegend=True,
            )
        )
        groups.append("table")
    buttons = [
        dict(
            label=label,
            method="update",
            args=[
                {"visible": [g in [split, "table"] for g in groups]},
                {"title": f"Measured object points — {label}"},
            ],
        )
        for split, label in [
            ("all", "All observations"),
            ("train", "Training observations"),
            ("validation", "Held-out observations"),
        ]
    ]
    fig.update_layout(
        title="Measured object points — All observations",
        scene=dict(
            xaxis_title="World x (m)",
            yaxis_title="World y (m)",
            zaxis_title="World z (m)",
            aspectmode="data",
        ),
        updatemenus=[
            dict(type="buttons", direction="right", buttons=buttons, x=0, y=1.10)
        ],
        margin=dict(l=0, r=0, t=100, b=0),
        height=780,
        legend=dict(x=0, y=0.98),
    )
    html = fig.to_html(full_html=True, include_plotlyjs=True)
    note = '<div style="font:16px system-ui;padding:16px;line-height:1.5"><b>Observed surfaces only; no model or simulation geometry.</b> Drag to rotate, scroll to zoom, click legend to hide objects. Three axes use equal metres. Display capped at 8,000 points per object/split by deterministic uniform sampling; complete fused points and per-frame points remain in NPZ. Table rectangle shows robust bounds of observed support, not complete physical table dimensions. World is first-frame camera (right/down/forward). Object splits are listed in observations.json. A held-out split is optional.</div>'
    html = html.replace("<body>", "<body>" + note)
    (out / "interactive_pointclouds.html").write_text(html)


def estimate_support(bg, bg_val):
    table = fit_table(np.concatenate(bg) if bg else np.empty((0, 3)))
    n = np.array(table["normal"])
    d = table["offset_m"]
    anchor = np.zeros(3)
    axis = np.eye(3)[np.argmin(abs(n))]
    origin = anchor + (d - n @ anchor) * n
    u = axis - n * (axis @ n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    allbg = np.concatenate(bg + bg_val)
    inlierbg = allbg[abs(allbg @ n - d) < CFG["table_validation_near_m"]]
    if not len(inlierbg):
        raise MissingSupport("No observed support footprint")
    uv = (inlierbg - origin) @ np.c_[u, v]
    table.update(
        origin_world_m=origin.tolist(),
        basis_u_world=u.tolist(),
        basis_v_world=v.tolist(),
        observed_uv_bounds_m=np.percentile(uv, [0.5, 99.5], axis=0).tolist(),
        footprint_limitation="Observed depth support only, robust 0.5/99.5 percentiles; not complete physical table dimensions",
        fit_split="train only",
    )
    if bg_val:
        vp = np.concatenate(bg_val)
        vr_all = abs(vp @ n - d)
        near = vr_all < CFG["table_validation_near_m"]
        vr = vr_all[near]
        table.update(
            validation_table_plane_p95_m=float(np.percentile(vr, 95))
            if len(vr)
            else None,
            validation_metric_scope=f"Only near-plane samples with absolute residual < {CFG['table_validation_near_m']} m; all eligible background statistics and coverage also reported",
            validation_background_eligibility="Outside object/exclusion masks, valid non-edge depth; configured sensor-range filter",
            validation_near_plane_inlier_count=int(near.sum()),
            validation_eligible_background_count=len(vr_all),
            validation_near_plane_fraction=float(near.mean()) if len(near) else None,
            validation_all_eligible_background_p95_m=float(np.percentile(vr_all, 95))
            if len(vr_all)
            else None,
            validation_all_eligible_background_median_m=float(np.median(vr_all))
            if len(vr_all)
            else None,
        )
    return table


def plot_observations(out, doc):
    """Render diagnostics from persisted points; no segmentation or refit needed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = doc["table_plane_world"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for oid, item in doc["objects"].items():
        with np.load(out / item["all"]["points_path"]) as data:
            xyz = data["points_world_m"]
        xyz = xyz[:: max(1, len(xyz) // 5000)]
        if table:
            xyz = (xyz - table["origin_world_m"]) @ np.array(
                [table[k] for k in ("basis_u_world", "basis_v_world", "normal")]
            ).T
        for index, axis in enumerate(axes):
            axis.scatter(xyz[:, 0], xyz[:, index + 1], s=1, label=oid)
    for axis, label in zip(axes, ("y", "height" if table else "z")):
        axis.set(xlabel="x (m)", ylabel=label + " (m)", aspect="equal")
        if doc["objects"]:
            axis.legend(markerscale=4)
    fig.suptitle(
        "Observed surfaces: "
        + ("support coordinates" if table else "camera world; support unresolved")
    )
    fig.tight_layout()
    fig.savefig(out / "observed_pointclouds.png", dpi=170)
    plt.close(fig)
    interactive_plot(out, doc["objects"], table)
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>RGB-D observations</title>'
        '<h1>Observed surfaces</h1><p><a href="interactive_pointclouds.html">Interactive point clouds</a> · '
        '<a href="observations.json">Measurements and limitations</a></p><img style="max-width:100%" src="observed_pointclouds.png">'
    )


def requested_split(value):
    if value not in ("train", "validation"):
        raise ValueError("Expected train or validation for split")
    return value


def fuse_object(out, oid, rows):
    # Load each per-view archive once. Without a holdout, "train" and "all" are identical.
    from shutil import copyfile

    clouds = []
    for row in rows:
        with np.load(out / row["points_path"]) as data:
            clouds.append((row, data["points_world_m"], data["rgb"]))
    groups = {}
    for split in ("all", "train", "validation"):
        subset = [c for c in clouds if split == "all" or c[0]["split"] == split]
        if not subset:
            continue
        filename = f"{oid}_{split}.npz"
        if split != "all" and len(subset) == len(clouds):
            # Keep established filenames without running voxelization/compression twice.
            copyfile(out / groups["all"]["points_path"], out / filename)
            groups[split] = dict(groups["all"], points_path=filename)
            continue
        points = np.concatenate([xyz for _, xyz, _ in subset])
        colors = np.concatenate([rgb for _, _, rgb in subset])
        ids = np.concatenate(
            [np.full(len(xyz), row["frame_index"]) for row, xyz, _ in subset]
        )
        fused, rgb, support = voxel_fuse(points, colors, ids)
        np.savez_compressed(
            out / filename,
            points_world_m=fused.astype(np.float32),
            rgb=rgb,
            observing_frame_count=support,
        )
        groups[split] = dict(
            points_path=filename,
            points=len(fused),
            source_frames=[row["frame_index"] for row, _, _ in subset],
            observed_extent_world_xyz_m=np.ptp(fused, axis=0).tolist(),
            median_observing_frames=float(np.median(support)),
        )
        if split == "all":
            write_ply(out / f"{oid}_observed.ply", fused, rgb)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("poses", "depth-manifest", "masks", "output", "config"):
        p.add_argument("--" + key)
    p.add_argument(
        "--plots", action="store_true", help="Also render point-cloud diagnostics"
    )
    p.add_argument(
        "--plot-existing",
        type=Path,
        metavar="DIR",
        help="Render plots from saved observations, without running fusion",
    )
    a = p.parse_args()
    if a.plot_existing:
        if any((a.poses, a.depth_manifest, a.masks, a.config, a.output, a.plots)):
            p.error("Use --plot-existing by itself")
        plot_observations(
            a.plot_existing,
            json.loads((a.plot_existing / "observations.json").read_text()),
        )
        return
    if not all((a.poses, a.depth_manifest, a.masks, a.config, a.output)):
        p.error(
            "Fusion needs --poses, --depth-manifest, --masks, --config and --output"
        )
    global CFG
    config = read_config(a.config)
    CFG = config["fusion"]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(exist_ok=True)
    pp = Path(a.poses)
    pd = json.loads(pp.read_text())
    poses = {f["frame_index"]: f for f in pd["frames"]}
    dp = Path(a.depth_manifest)
    dd = json.loads(dp.read_text())
    depths = {f["frame_id"]: f for f in dd["frames"]}
    mp = Path(a.masks)
    md = json.loads(mp.read_text())
    K = np.array(pd["K_integer_center"])
    invK = np.linalg.inv(K)
    selected = [
        f
        for f in md["frames"]
        if poses.get(f["frame_index"], {}).get("reliable")
        and f["frame_index"] in depths
        and f.get("static_approved") is True
    ]
    if not selected:
        raise ValueError(
            "No static-approved masks with reliable poses and aligned depth"
        )
    # Old frozen configs retain their stride unless a manifest explicitly selects a split.
    sampling = config.get("sampling", {})
    legacy = set()
    if sampling.get("validation_every", 0) > 0:
        legacy = {
            f["frame_index"]
            for f in selected[
                sampling.get("validation_offset", 0) :: sampling["validation_every"]
            ]
        }
    if len({f["frame_index"] for f in selected}) != len(selected):
        raise ValueError(
            "Duplicate selected frame; group its object masks under one frame"
        )
    objects = defaultdict(list)
    bg = []
    bg_val = []
    frame_records = []
    for f in selected:
        idx = f["frame_index"]
        frame_split = requested_split(
            f.get("split", "validation" if idx in legacy else "train")
        )
        pose = poses[idx]
        T = np.array(pose["T_world_camera"])
        with np.load(resolve(depths[idx]["depth_path"], dp.parent)) as archive:
            dep = archive["depth"]
        rgb = cv2.cvtColor(
            cv2.imread(str(resolve(pose["rgb_path"], pp.parent))), cv2.COLOR_BGR2RGB
        )
        valid = np.isfinite(dep) & (dep > 0)
        safe = np.where(valid, dep, 0).astype(np.float32)
        local_hi = cv2.dilate(
            safe,
            np.ones(
                (CFG["depth_edge_window_pixels"], CFG["depth_edge_window_pixels"]),
                np.uint8,
            ),
        )
        local_lo = cv2.erode(
            safe,
            np.ones(
                (CFG["depth_edge_window_pixels"], CFG["depth_edge_window_pixels"]),
                np.uint8,
            ),
        )
        edge = (local_hi - local_lo) > CFG["depth_edge_max_range_m"]
        allmask = np.zeros(dep.shape, np.uint8)
        rr = []
        for obj in f["objects"]:
            oid = obj["object_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", oid):
                raise ValueError("Invalid object ID in mask manifest")
            if any(r["object_id"] == oid for r in rr):
                raise ValueError(f"Duplicate mask for {oid} at frame {idx}")
            split = requested_split(obj.get("split", frame_split))
            raw = cv2.imread(
                str(resolve(obj["mask_path"], mp.parent)), cv2.IMREAD_GRAYSCALE
            )
            if raw is None:
                raise FileNotFoundError(obj["mask_path"])
            if raw.shape != dep.shape:
                raise ValueError(f"Mask/depth resolution mismatch {idx} {oid}")
            raw = raw > 0
            allmask |= raw.astype(np.uint8)
            inside = (
                cv2.erode(
                    raw.astype(np.uint8),
                    np.ones((2 * CFG["mask_erosion_pixels"] + 1,) * 2, np.uint8),
                )
                > 0
            )
            keep = inside & valid & ~edge
            metadata = dict(
                visibility=obj.get("visibility"),
                truncated=bool(obj.get("truncated", False)),
                mask_quality=obj.get("mask_quality"),
                object_status=obj.get("status"),
                object_id=oid,
                frame_index=idx,
                split=split,
                mask_path=str(resolve(obj["mask_path"], mp.parent).resolve()),
                T_world_camera=T.tolist(),
            )
            # A mask with no trustworthy depth can still explain external occlusion.
            count = int(keep.sum())
            if count < max(1, CFG["min_points_per_view"]):
                rr.append(
                    dict(
                        **metadata,
                        status="insufficient_valid_interior_depth",
                        valid_interior_pixels=count,
                    )
                )
                continue
            xyz, uv = backproject(
                dep,
                keep,
                invK,
                T,
                stride=max(1, int(np.ceil(count / CFG["max_points_per_view"]))),
            )
            col = rgb[uv[:, 1], uv[:, 0]]
            path = f"frames/{oid}_{idx:06d}.npz"
            np.savez_compressed(
                out / path,
                points_world_m=xyz.astype(np.float32),
                uv_integer=uv.astype(np.int32),
                rgb=col,
                frame_index=idx,
            )
            row = dict(
                **metadata,
                points_path=path,
                point_count=len(xyz),
                original_mask_pixels=int(raw.sum()),
                eroded_valid_pixels=int((inside & valid).sum()),
                depth_edge_rejected_pixels=int((inside & valid & edge).sum()),
            )
            objects[oid].append(row)
            rr.append(row)
        outside = cv2.dilate(allmask, np.ones((17, 17), np.uint8)) == 0
        if f.get("background_exclusion_mask_path"):
            excluded = cv2.imread(
                str(resolve(f["background_exclusion_mask_path"], mp.parent)),
                cv2.IMREAD_GRAYSCALE,
            )
            if excluded is None or excluded.shape != dep.shape:
                raise ValueError("Invalid background exclusion mask")
            outside &= excluded == 0
        outside &= (dep > CFG["support_min_depth_m"]) & (
            dep < CFG["support_max_depth_m"]
        )
        bxyz, buv = backproject(
            dep, outside & valid & ~edge, invK, T, stride=CFG["background_stride"]
        )
        (bg_val if frame_split == "validation" else bg).append(bxyz)
        frame_records.append(dict(frame_index=idx, split=frame_split, objects=rr))
        print(
            f"frame {idx}: "
            + ",".join(f"{r['object_id']}:{r.get('point_count', 0)}" for r in rr),
            flush=True,
        )
    try:
        table = estimate_support(bg, bg_val)
        support_status = "estimated_requires_review"
    except MissingSupport as error:
        table = None
        support_status = str(error)
    summary = {}
    for oid, rows in objects.items():
        summary[oid] = fuse_object(out, oid, rows)
    doc = dict(
        schema="masked-rgbd-observations-v1",
        world_frame=pd["world_frame"],
        poses_path=str(pp.resolve()),
        depth_manifest_path=str(dp.resolve()),
        segmentation_manifest_path=str(mp.resolve()),
        K_integer_center=K.tolist(),
        image_size=[dd["width"], dd["height"]],
        parameters=CFG,
        split=dict(
            method="Frame defaults; per-object source_frames are authoritative",
            train_frames=[
                r["frame_index"] for r in frame_records if r["split"] == "train"
            ],
            validation_frames=[
                r["frame_index"] for r in frame_records if r["split"] == "validation"
            ],
        ),
        table_plane_world=table,
        support_status=support_status,
        objects=summary,
        frames=frame_records,
        limitations=[
            "Only visible surfaces observed; extrema are not complete physical object bounds.",
            "Partial silhouettes and single-view surfaces are retained with observation count.",
            dd.get("sensor", {}).get(
                "limitation",
                "Sensor quality must be reviewed from acquisition metadata.",
            ),
            "No generated model has been loaded or fitted.",
        ],
    )
    (out / "observations.json").write_text(json.dumps(doc, indent=2) + "\n")
    if a.plots or CFG.get("render_diagnostics", True):
        plot_observations(out, doc)
    print(
        json.dumps(
            dict(
                objects={
                    k: {s: v["points"] for s, v in x.items()}
                    for k, x in summary.items()
                },
                table=table,
                support_status=support_status,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
