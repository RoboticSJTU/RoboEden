"""Reusable native-render observations and contact diagnostics."""
import json, hashlib
from pathlib import Path
import cv2, numpy as np
from scipy.spatial.transform import Rotation

def pose(matrix):
    import sapien
    a = np.asarray(matrix)
    return sapien.Pose(a[:3, 3], Rotation.from_matrix(a[:3, :3]).as_quat()[[3, 0, 1, 2]])


def basis(normal):
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    x = np.array([1., 0., 0.])
    x -= n * (x @ n)
    if np.linalg.norm(x) < .1:
        x = np.array([0., 1., 0.])
        x -= n * (x @ n)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(n, x), n])


def look_at(eye, target, up):
    z = np.asarray(target) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    result = np.eye(4)
    result[:3, :3] = np.column_stack([x, y, z])
    result[:3, 3] = eye
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def support_metrics(o, table):
    import trimesh
    model = trimesh.load(o['visual_mesh'], force='scene')
    mesh = model.to_mesh() if hasattr(model, 'to_mesh') else model.dump(concatenate=True)
    t = np.asarray(o['T_world_model_rigid'])
    vertices = (mesh.vertices * np.asarray(o['xyz_scale'])) @ t[:3, :3].T + t[:3, 3]
    heights = vertices @ np.asarray(table['normal']) - table['offset_m']
    return dict(min_vertex_height_m=float(heights.min()),
                visual_mesh_penetration_m=float(max(0, -heights.min())),
                visual_mesh_support_gap_m=float(max(0, heights.min())),
                vertices_below_plane=int(np.sum(heights < 0)), vertices=len(heights),
                method='All visual mesh vertices against measured support plane; geometric evidence, not a contact test')


def contacts(scene):
    result = []
    for c in scene.native.get_contacts():
        points = list(c.points)
        if not points:
            continue
        def name(body):
            return getattr(getattr(body, 'entity', None), 'name', getattr(body, 'name', 'unknown'))
        result.append(dict(body0=name(c.bodies[0]), body1=name(c.bodies[1]),
                           min_separation_m=float(min(p.separation for p in points)),
                           impulse_sum_Ns=float(sum(np.linalg.norm(p.impulse) for p in points)),
                           points=len(points)))
    return result


def native_dynamic(actor):
    import sapien
    return actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def caption(rgb, text):
    a = rgb.copy()
    cv2.rectangle(a, (0, 0), (a.shape[1], 34), (18, 24, 32), -1)
    cv2.putText(a, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1, cv2.LINE_AA)
    return a


def observed_masks(observation_frame):
    masks = {}
    for obj in observation_frame.get('objects', []):
        if 'mask_path' not in obj:
            continue
        mask = cv2.imread(obj['mask_path'], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(obj['mask_path'])
        masks[obj['object_id']] = mask > 0
    return masks


def object_metrics(frame_id, split, render, observed_depth, masks, ids, output, metadata, occlusion_tolerance_m=.005):
    result = []
    for name, actor_ids in ids.items():
        predicted = np.isin(render.segmentation, actor_ids)
        cv2.imwrite(str(output / f'{frame_id:06d}_{name}_mask.png'), predicted.astype(np.uint8) * 255)
        if name not in masks:
            result.append(dict(frame_id=frame_id, split=split, object_id=name, status='missing_observed_mask'))
            continue
        observed = masks[name]
        assert observed.shape == predicted.shape
        meta = metadata.get(name, {})
        image_boundary = bool(observed[0].any() or observed[-1].any() or observed[:, 0].any() or observed[:, -1].any())
        other = np.zeros(observed.shape, bool)
        for other_name, other_mask in masks.items():
            if other_name != name:
                other |= other_mask
        good_depth = np.isfinite(observed_depth) & np.isfinite(render.depth) & (observed_depth > 0) & (render.depth > 0)
        # Only exclude independently observed foreground objects in front of this mesh.
        # Do not remove arbitrary background disagreement or target-shape residuals.
        occluded = predicted & other & good_depth & (observed_depth < render.depth - occlusion_tolerance_m)
        filtered = predicted & ~occluded
        def iou(a, z):
            union = np.count_nonzero(a | z)
            return float(np.count_nonzero(a & z) / union) if union else None
        overlap = filtered & observed & good_depth
        residual = render.depth[overlap] - observed_depth[overlap]
        interior = cv2.erode((filtered & observed).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        interior_residual = render.depth[interior & good_depth] - observed_depth[interior & good_depth]
        result.append(dict(frame_id=frame_id, split=split, object_id=name, status='measured',
            visibility=meta.get('visibility', 'unknown'), mask_quality=meta.get('mask_quality', 'unknown'),
            truncated=bool(meta.get('truncated', image_boundary)), observed_mask_touches_image_boundary=image_boundary,
            silhouette_scope='visible in-image pixels only; no amodal or off-image completion inference',
            observed_pixels=int(observed.sum()), rendered_pixels=int(predicted.sum()),
            observed_foreground_occluded_pixels=int(occluded.sum()),
            visible_mask_iou_raw=iou(predicted, observed), visible_mask_iou_occlusion_filtered=iou(filtered, observed),
            depth_overlap_pixels=int(overlap.sum()),
            depth_abs_p50_m=float(np.median(np.abs(residual))) if len(residual) else None,
            depth_abs_p95_m=float(np.quantile(np.abs(residual), .95)) if len(residual) else None,
            depth_signed_p50_m=float(np.median(residual)) if len(residual) else None,
            depth_interior_erosion_pixels=2, depth_interior_pixels=int(len(interior_residual)),
            depth_interior_abs_p95_m=float(np.quantile(np.abs(interior_residual), .95)) if len(interior_residual) else None))
    return result


def write_depth_evidence(out, frame_id, render, observed_depth, masks, ids,
                         occlusion_tolerance_m=.005, residual_limit_mm=30.):
    """Persist the existing capture; never render again or alter metric inputs.

    Signed residual is rendered camera-Z minus observed sensor camera-Z. Only
    finite, positive, visible mask-overlap depths are compared, matching the
    scalar metric's independently-observed foreground exclusion.
    """
    rows = []
    good = (np.isfinite(observed_depth) & np.isfinite(render.depth)
            & (observed_depth > 0) & (render.depth > 0))
    for name, actor_ids in ids.items():
        if name not in masks:
            continue
        predicted = np.isin(render.segmentation, actor_ids)
        observed = np.asarray(masks[name], bool)
        other = np.zeros(observed.shape, bool)
        for other_name, other_mask in masks.items():
            if other_name != name:
                other |= other_mask
        occluded = predicted & other & good & (observed_depth < render.depth-occlusion_tolerance_m)
        overlap = predicted & ~occluded & observed & good
        yy, xx = np.where(predicted | observed)
        if not len(xx):
            continue
        x0, x1 = max(0, xx.min()-8), min(observed.shape[1], xx.max()+9)
        y0, y1 = max(0, yy.min()-8), min(observed.shape[0], yy.max()+9)
        crop = np.s_[y0:y1, x0:x1]
        residual = np.full(observed.shape, np.nan, np.float32)
        residual[overlap] = render.depth[overlap]-observed_depth[overlap]
        stem = f'depth_{frame_id:06d}_{name}'
        np.savez_compressed(out/(stem+'.npz'),
            observed_depth_m=observed_depth[crop], rendered_depth_m=render.depth[crop],
            residual_m=residual[crop], valid_overlap=overlap[crop],
            observed_mask=observed[crop], rendered_mask=predicted[crop],
            crop_xyxy=np.array([x0, y0, x1, y1]),
            sign_definition='rendered_camera_Z_minus_observed_sensor_camera_Z')
        values = np.concatenate([observed_depth[overlap], render.depth[overlap]])
        lo, hi = (np.quantile(values, [.01, .99]) if len(values) else [0., 1.])
        hi = max(hi, lo+1e-6)
        panels = []
        for depth, mask, label in ((observed_depth, observed, 'Sensor Z'),
                                   (render.depth, predicted, 'SAPIEN Z')):
            valid = mask & np.isfinite(depth) & (depth > 0)
            normalized = np.nan_to_num((depth[crop]-lo)/(hi-lo), nan=0., posinf=1., neginf=0.)
            color = cv2.applyColorMap((np.clip(normalized, 0, 1)*255).astype(np.uint8), cv2.COLORMAP_TURBO)
            color[~valid[crop]] = 70
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            panels.append((color, f'{label}: common {lo*1000:.0f}..{hi*1000:.0f} mm'))
        signed = np.nan_to_num(residual[crop]*1000/residual_limit_mm)
        signed = np.clip(signed, -1, 1)
        color = np.ones((*signed.shape, 3))*255
        color[..., 0] *= 1+np.minimum(signed, 0)
        color[..., 1] *= 1-np.abs(signed)
        color[..., 2] *= 1-np.maximum(signed, 0)
        color[~overlap[crop]] = 70
        panels.append((color.astype(np.uint8), 'Signed: SAPIEN Z - sensor Z'))
        shown = []
        for panel, title in panels:
            size = (max(160, round(panel.shape[1]*320/panel.shape[0])), 320)
            shown.append(caption(cv2.resize(panel, size), title))
        figure = np.concatenate(shown, axis=1)
        bar = np.full((54, figure.shape[1], 3), 245, np.uint8)
        cv2.putText(bar, f'Residual mm: BLUE -{residual_limit_mm:g} | WHITE 0 | RED +{residual_limit_mm:g}; clipped; gray invalid',
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
        gradient = np.linspace(-1, 1, max(1, figure.shape[1]-16))
        colors = np.stack([1+np.minimum(gradient, 0), 1-np.abs(gradient), 1-np.maximum(gradient, 0)], axis=1)*255
        bar[30:48, 8:figure.shape[1]-8] = colors.astype(np.uint8)
        cv2.imwrite(str(out/(stem+'.jpg')), cv2.cvtColor(np.concatenate([figure, bar]), cv2.COLOR_RGB2BGR))
        rows.append(dict(frame_id=frame_id, object_id=name, image=stem+'.jpg', arrays=stem+'.npz',
                         valid_overlap_pixels=int(overlap.sum()), residual_limit_mm=residual_limit_mm,
                         sign_definition='rendered camera-Z minus observed sensor camera-Z'))
    return rows


def write_object_crops(out, frame_id, rgb, render, masks, ids):
    """Show tiny observed objects at useful scale without hiding mask disagreement."""
    for name, actor_ids in ids.items():
        predicted = np.isin(render.segmentation, actor_ids)
        observed = masks.get(name, np.zeros(predicted.shape, bool))
        yy, xx = np.where(predicted | observed)
        if not len(xx):
            continue
        margin = max(12, int(max(np.ptp(xx), np.ptp(yy)) * .15))
        x0, x1 = max(0, xx.min() - margin), min(rgb.shape[1], xx.max() + margin + 1)
        y0, y1 = max(0, yy.min() - margin), min(rgb.shape[0], yy.max() + margin + 1)
        blend = rgb.copy()
        blend[predicted] = (.5 * blend[predicted] + .5 * render.rgb[predicted]).astype(np.uint8)
        for mask, color in ((observed, [255, 70, 200]), (predicted, [0, 255, 180])):
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            blend[edge] = color
        panels = []
        for a, title in ((rgb, 'Observed RGB'), (render.rgb, 'SAPIEN mesh'), (blend, 'Pink SAM / green mesh')):
            cropped = a[y0:y1, x0:x1]
            resized = cv2.resize(cropped, (int(cropped.shape[1] * 320 / cropped.shape[0]), 320))
            panels.append(caption(resized, title))
        cv2.imwrite(str(out / f'crop_{frame_id:06d}_{name}.jpg'), cv2.cvtColor(np.concatenate(panels, axis=1), cv2.COLOR_RGB2BGR))
