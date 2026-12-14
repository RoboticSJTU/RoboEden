#!/usr/bin/env python3
"""Semantic-first registration of selected generated meshes to observed RGB-D.

Without a separate or inline orientation review, export a review template and
unranked placement hypotheses when support is known. With a review, lock its
rotation and perform bounded, tolerance-aware per-axis scale and
translation adjustment. Geometry never decides orientation or quality acceptance.
Final triangle-render review and the Stage 3 transform contract remain unchanged.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from replication_runtime import read_config, save, sha


def resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


def accepted_models(manifest, object_id, mesh_path):
    manifest = Path(manifest)
    accepted = json.loads(manifest.read_text())
    inventory = resolve(accepted['inventory_path'], manifest.parent)
    if sha(inventory) != accepted['inventory_sha256']:
        raise ValueError('Inventory hash mismatch')
    ids = {o['id'] for o in json.loads(inventory.read_text())['objects']}
    if object_id not in ids or object_id not in accepted.get('objects', {}):
        raise ValueError('Object not in image-selected inventory')
    item = accepted['objects'][object_id]
    legacy_selection = accepted.get('main_reviewed') is True and accepted.get('status') == 'image_selected'
    if item.get('image_selected', legacy_selection) is not True:
        raise ValueError('Select the reviewed mesh for this object before fitting')
    path = resolve(item['mesh_path'], manifest.parent)
    if sha(path) != item.get('mesh_sha256'):
        raise ValueError(f'Accepted mesh hash mismatch: {object_id}')
    if path.resolve() != Path(mesh_path).resolve():
        raise ValueError('Requested mesh is not selected object mesh')
    return accepted


def load_mesh(path):
    mesh = trimesh.load(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_mesh() if hasattr(mesh, 'to_mesh') else mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError('Expected a nonempty triangle mesh')
    if not np.isfinite(mesh.vertices).all() or np.any(np.ptp(mesh.vertices, axis=0) < 1e-5):
        raise ValueError('Invalid or degenerate mesh extent')
    return mesh


def vector(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError('Expected a finite 3-vector')
    return result


def unit(value):
    result = vector(value)
    length = np.linalg.norm(result)
    if length < 1e-8:
        raise ValueError('Direction must be nonzero')
    return result / length


def direction_basis(up, front):
    """Construct a right-handed basis; front is a signed direction, not an axis."""
    up = unit(up)
    front = unit(front)
    front = front - up * (up @ front)
    if np.linalg.norm(front) < 1e-3:
        raise ValueError('Up and front must not be parallel')
    front = unit(front)
    return np.column_stack([np.cross(up, front), up, front])


def rotation_from_review(review):
    if ('R_world_model' in review) == ('directions' in review):
        raise ValueError('Supply exactly one of R_world_model or directions')
    if 'directions' in review:
        d = review['directions']
        rotation = direction_basis(d['world_up'], d['world_front']) @ direction_basis(d['model_up'], d['model_front']).T
    else:
        rotation = np.asarray(review['R_world_model'], dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError('Orientation must be a proper rotation; reflections are not allowed')
    return rotation


def read_review(path, object_id, mesh_path, observation_path, doc, review=None):
    if review is None:
        review = json.loads(path.read_text())
    if review.get('object_id') != object_id or review.get('reviewed', review.get('main_reviewed')) is not True:
        raise ValueError('Orientation needs a reviewed direction for this object')
    if review.get('mesh_sha256') != sha(mesh_path) or review.get('observations_sha256') != sha(observation_path):
        raise ValueError('Orientation review bytes are stale')
    if review.get('orientation_status') not in ('confirmed', 'symmetry_equivalent') or not review.get('reason', '').strip():
        raise ValueError('Unresolved orientation cannot become a fit; document confirmed or equivalent orientation')
    frames = review.get('source_frames', [])
    observations = doc['objects'][object_id]
    known = set(observations['train']['source_frames']) | set(observations.get('validation', {}).get('source_frames', []))
    if set(frames) - known and doc.get('poses_path'):
        poses = json.loads(resolve(doc['poses_path'], observation_path.parent).read_text())
        known.update(row['frame_index'] for row in poses['frames'] if row.get('reliable'))
    if set(frames) - known:
        raise ValueError('Orientation evidence must use frames from this recording')
    if review.get('same_state_confirmed') is False:
        raise ValueError('Use observations of one unchanged object/articulation state')
    evidence = review.get('evidence', [])
    hashes = {}
    for reference in evidence:
        target = resolve(reference, path.parent)
        if not target.is_file():
            raise FileNotFoundError(target)
        hashes[str(target.resolve())] = sha(target)
    rotation = rotation_from_review(review)
    support = review.get('support_plane_world')
    if support is not None:
        if not support.get('supporter') or not support.get('source'):
            raise ValueError('Support must name its observed supporter and evidence source')
        normal = unit(support['normal'])
        offset = float(support['offset_m'])
        if not np.isfinite(offset) or not np.isclose(np.linalg.norm(support['normal']), 1):
            raise ValueError('Support plane needs a unit normal and finite offset')
        support = {**support, 'normal': normal.tolist(), 'offset_m': offset}
    return review, rotation, support, hashes


def approximate_pose(vertices, points, rotation):
    """Initialize only: partial observed extents are not full object dimensions."""
    local = points @ rotation
    lo, hi = np.percentile(local, [2, 98], axis=0)
    model_lo, model_hi = np.min(vertices, axis=0), np.max(vertices, axis=0)
    ratios = (hi - lo) / (model_hi - model_lo)
    positive = ratios[ratios > 1e-6]
    if len(positive) < 2:
        raise ValueError('Insufficient observed extent; select another recorded view')
    scale = float(np.median(positive))
    translation = ((lo + hi) / 2 - (model_lo + model_hi) / 2 * scale) @ rotation.T
    return scale, translation


def scale_vector(scale):
    values = np.asarray(scale, dtype=float)
    if values.ndim == 0:
        values = np.repeat(values, 3)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Scale must contain three positive finite values')
    return values


def transform_fields(scale, rotation, translation):
    scale = scale_vector(scale)
    rigid = np.eye(4)
    rigid[:3, :3] = rotation
    rigid[:3, 3] = translation
    matrix = rigid.copy()
    matrix[:3, :3] *= scale
    return dict(xyz_scale=scale.tolist(), T_world_model_rigid=rigid.tolist(), model_to_world=matrix.tolist())


def fit_fixed_orientation(vertices, samples, points, rotation, scale, translation, cfg, support=None):
    """Keep the reviewed rotation exactly; stop inside a coarse geometric tolerance."""
    scale = scale_vector(scale)
    mode = cfg['scale_mode']
    if mode not in ('uniform', 'anisotropic'):
        raise ValueError('Unsupported fitting scale mode')
    if mode == 'uniform' and not np.allclose(scale, scale[0], rtol=1e-6, atol=0):
        raise ValueError('Uniform mode requires equal initial scale factors')
    scale_count = 3 if mode == 'anisotropic' else 1
    zero = np.zeros(scale_count + 3)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    centered = vertices - center
    sampled = samples - center
    origin = vector(translation) + rotation @ (center * scale)
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0) * scale))
    tolerance = max(cfg['distance_tolerance_m'], cfg['relative_distance_tolerance'] * diagonal)
    shift_limit = min(cfg['max_translation_m'], max(cfg['min_translation_m'], cfg['translation_fraction'] * diagonal))
    normal = np.asarray(support['normal']) if support else None

    def unpack(x):
        s = scale * np.exp(x[:scale_count])
        t_center = origin + x[scale_count:]
        if support is not None:
            bottom = np.min((centered * s) @ rotation.T @ normal) + t_center @ normal
            t_center = t_center + (support['offset_m'] - bottom) * normal
        return s, t_center

    # Support is a separately reviewed placement constraint, never a scale objective.
    _, supported_origin = unpack(zero)
    support_shift = float(np.linalg.norm(supported_origin - origin))
    if support_shift > shift_limit:
        raise ValueError('Support correction exceeds placement range; review the supporter or initial placement')

    def distances(x):
        s, t = unpack(x)
        return cKDTree((sampled * s) @ rotation.T + t).query(points, workers=1)[0]

    calls = 0
    def residual(x):
        nonlocal calls
        calls += 1
        error = np.maximum(distances(x) - tolerance, 0)
        # Visible observations only. Weak prior avoids unnecessary scale/position drift.
        return np.r_[error / np.sqrt(len(error)), x[:scale_count] * tolerance * .1, x[scale_count:] * .1]

    start = time.perf_counter()
    initial = distances(zero)
    x = zero.copy()
    nfev = 0
    reason = 'already_within_coarse_tolerance'
    if np.quantile(initial, cfg['coverage_quantile']) > tolerance:
        fraction = cfg['scale_adjustment_fraction']
        # Bound total center displacement, including initial contact adjustment.
        # Tangential steps use a conservative component bound within the sphere.
        remaining = (shift_limit - support_shift) / np.sqrt(3)
        if remaining > 1e-8:
            lower = np.r_[np.repeat(np.log(1 - fraction), scale_count), np.repeat(-remaining, 3)]
            upper = np.r_[np.repeat(np.log(1 + fraction), scale_count), np.repeat(remaining, 3)]
            result = least_squares(residual, x, bounds=(lower, upper), max_nfev=cfg['max_nfev'],
                                   diff_step=1e-3, ftol=.02, xtol=.002, gtol=1e-5)
            x = result.x
            nfev = result.nfev
            reason = 'bounded_adjustment_finished' if result.success else 'adjustment_budget_exhausted'
        else:
            reason = 'support_uses_placement_range'
    s, t_center = unpack(x)
    # A scale change can move the bottom. Do not silently exceed the reviewed range.
    if np.linalg.norm(t_center - origin) > shift_limit + 1e-8:
        x = zero.copy()
        s, t_center = unpack(x)
        reason = 'kept_initial_support_pose_to_respect_placement_range'
    final = distances(x)
    translation = t_center - rotation @ (center * s)
    return s, translation, dict(
        rotation_locked=True, scale_mode=mode, nfev=nfev, residual_calls=calls,
        stop_reason=reason, elapsed_seconds=time.perf_counter() - start,
        distance_tolerance_m=tolerance, coverage_quantile=cfg['coverage_quantile'],
        initial_distance_quantile_m=float(np.quantile(initial, cfg['coverage_quantile'])),
        final_distance_quantile_m=float(np.quantile(final, cfg['coverage_quantile'])),
        within_coarse_tolerance=bool(np.quantile(final, cfg['coverage_quantile']) <= tolerance),
        scale_ratio=(s / scale).tolist(), center_translation_change_m=float(np.linalg.norm(t_center - origin)),
        translation_limit_m=shift_limit, initial_support_adjustment_m=support_shift,
        uses_hidden_surface_to_observation_loss=False)


def export_candidates(mesh, points, doc, object_id, cfg, output, mesh_path, observation_path):
    table = doc.get('table_plane_world')
    candidates_yaw = ()
    if table:
        up = unit(table['normal'])
        initial = direction_basis(up, unit(table['basis_u_world']))
        candidates_yaw = np.linspace(0, 2 * np.pi, cfg['yaw_candidates'], endpoint=False)
    candidates = []
    for index, yaw in enumerate(candidates_yaw):
        rotation = Rotation.from_rotvec(up * yaw).as_matrix() @ initial
        scale, translation = approximate_pose(mesh.vertices, points, rotation)
        fields = transform_fields(scale, rotation, translation)
        path = output / f'candidate_{index:02d}.glb'
        placed = mesh.copy()
        placed.apply_transform(fields['model_to_world'])
        placed.export(path)
        candidates.append(dict(candidate_id=index, R_world_model=rotation.tolist(),
                               translation_world=translation.tolist(), **fields, placed_model_path=str(path.resolve())))
    result = dict(schema='semantic-orientation-candidates-v1', object_id=object_id,
                  mesh_sha256=sha(mesh_path), observations_sha256=sha(observation_path),
                  status='needs_agent_orientation_review', candidates=candidates,
                  support_available=bool(table),
                  selection='Unranked previews, not fitted or accepted. No candidate is selected by geometric cost.',
                  limitation='Y-up initial hypotheses and partial-depth extent estimates only; supply a reviewed arbitrary rotation if needed.')
    save(output / 'orientation_candidates.json', result)
    template = dict(object_id=object_id, mesh_sha256=sha(mesh_path), observations_sha256=sha(observation_path),
                    main_reviewed=False, orientation_status='unresolved', same_state_confirmed=False,
                    source_frames=[], critical_features=[], reason='', evidence=[],
                    R_world_model=None, xyz_scale=None, translation_world=None)
    save(output / 'orientation_review.template.json', template)
    return dict(status=result['status'], candidates_path=str((output / 'orientation_candidates.json').resolve()),
                next_step='Review reference/model renders, fill orientation review, then rerun with --orientation-review in a new directory. No fit.json has been produced.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('observations', 'object-id', 'mesh', 'output', 'acceptance-manifest', 'config'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--orientation-review', help='Reviewed direction; overrides the selected object entry. Without either review, write a template, not a fit.')
    args = parser.parse_args()
    cfg = read_config(args.config)['fitting']
    if cfg.get('method') != 'semantic_first':
        raise ValueError('Use a semantic_first configuration for a new run; do not rewrite historical snapshots')
    acceptance = Path(args.acceptance_manifest)
    selected = accepted_models(acceptance, args.object_id, args.mesh)['objects'][args.object_id]
    observation_path = Path(args.observations)
    doc = json.loads(observation_path.read_text())
    obs = doc['objects'].get(args.object_id, {})
    if not obs.get('train', {}).get('source_frames'):
        raise ValueError('Need usable same-state fitting depth for this object; a validation view is optional')
    heldout = obs.get('validation', {}).get('source_frames', [])
    if set(obs['train']['source_frames']) & set(heldout):
        raise ValueError('Training and validation frames overlap')
    with np.load(resolve(obs['train']['points_path'], observation_path.parent)) as data:
        points = np.asarray(data['points_world_m'], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Training points must be finite and nonempty')
    mesh = load_mesh(args.mesh)
    inline = selected.get('orientation_review') if not args.orientation_review else None
    review_path = Path(args.orientation_review) if args.orientation_review else None
    if inline is not None:
        review_path = acceptance
    if review_path:
        review, rotation, support, evidence = read_review(review_path, args.object_id, args.mesh, observation_path, doc, inline)
        if review.get('xyz_scale') is None:
            scale, translation = approximate_pose(mesh.vertices, points, rotation)
        else:
            scale = scale_vector(review['xyz_scale'])
            # Recenter the coarse estimate at the reviewed scale when no translation is supplied.
            local = points @ rotation
            center = np.mean(np.percentile(local, [2, 98], axis=0), axis=0)
            translation = (center - np.mean(mesh.bounds, axis=0) * scale) @ rotation.T
        if review.get('translation_world') is not None:
            translation = vector(review['translation_world'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use a new empty output directory; do not overwrite previous evidence')
    if not review_path:
        print(json.dumps(export_candidates(mesh, points, doc, args.object_id, cfg, output, args.mesh, observation_path)), flush=True)
        return
    rng = np.random.default_rng(cfg['seed'])
    observed = points[rng.choice(len(points), min(cfg['observed_samples'], len(points)), replace=False)]
    np.random.seed(cfg['seed'])
    samples, _ = trimesh.sample.sample_surface(mesh, cfg['model_surface_samples'])
    scale, translation, optimizer = fit_fixed_orientation(mesh.vertices, samples, observed, rotation, scale, translation, cfg, support)
    fields = transform_fields(scale, rotation, translation)
    world = samples * scale @ rotation.T + translation
    placed = mesh.copy()
    placed.apply_transform(fields['model_to_world'])
    placed.export(output / 'placed_model.glb')
    np.savez_compressed(output / 'model_surface_world.npz', points_world_m=world.astype(np.float32))
    tree = cKDTree(world)
    metrics = {}
    for split in ('train', 'validation'):
        if split not in obs:
            continue
        with np.load(resolve(obs[split]['points_path'], observation_path.parent)) as data:
            values = data['points_world_m']
        distances = tree.query(values, workers=1)[0]
        metrics[split] = dict(observed_to_model_sample_distance_median_m=float(np.median(distances)),
                              p95_m=float(np.percentile(distances, 95)), observed_points=len(values),
                              note='Diagnostic only; no orientation selection, quality gate or automatic retry')
    used_for_direction = sorted(set(heldout) & set(review.get('source_frames', [])))
    diagnostic_status = ('not_available' if not heldout else 'used_for_orientation' if used_for_direction
                         else 'held_out_from_fit')
    receipt = dict(schema='semantic-first-rgbd-fit-v1', object_id=args.object_id,
                   mesh_path=str(Path(args.mesh).resolve()), mesh_sha256=sha(args.mesh),
                   acceptance_manifest=str(acceptance.resolve()), acceptance_manifest_sha256=sha(acceptance),
                   observations_path=str(observation_path.resolve()), world_frame=doc['world_frame'],
                   **fields, transformation='world = R @ diag(xyz_scale) @ model_local + translation; model_to_world already contains scale',
                   placed_model_path=str((output / 'placed_model.glb').resolve()),
                   orientation_review_path=str(review_path.resolve()), orientation_review_sha256=sha(review_path),
                   orientation_status=review['orientation_status'], orientation_evidence_sha256=evidence,
                   critical_features=review.get('critical_features', []), support_plane_world=support,
                   selected_quality=selected.get('quality_accepted'), selected_limitations=selected.get('limitations', []),
                   metrics=metrics, validation_status=diagnostic_status,
                   validation_frames_used_for_orientation=used_for_direction, optimizer=optimizer, status='needs_preview_review',
                   render_validation=dict(status='required', train_frames=obs['train']['source_frames'],
                                          heldout_frames=sorted(set(heldout) - set(used_for_direction)),
                                          priorities=['Direction and critical features', 'Approximate size and relative layout', 'Usable support'],
                                          camera_source='Measured per-frame T_world_camera and calibrated intrinsics; never adjusted by fitting'))
    if support:
        receipt['support_min_height_m'] = float(np.min(placed.vertices @ np.asarray(support['normal']) - support['offset_m']))
    save(output / 'fit.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
