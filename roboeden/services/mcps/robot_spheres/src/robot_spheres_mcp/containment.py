"""Explicit inner approximations for grasping links, checked against source solids."""
import json
from pathlib import Path
import numpy as np
import trimesh


def sphere_clearances(geometry, centers):
    primitive = geometry['analytic_sphere']
    if primitive is not None:
        return primitive[3] - np.linalg.norm(centers - primitive[:3], axis=1)
    mesh = geometry['mesh']
    if geometry['kind'] == 'cylinder':
        raise ValueError('Inner cylinder containment needs an analytic cylinder adapter')
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError('Inner containment requires a closed, consistently oriented source solid')
    distance = trimesh.proximity.closest_point(mesh, centers)[1]
    return np.where(mesh.contains(centers), distance, -distance)


def validate_inner(model, records, links, margin_m):
    if len(set(links)) != len(links) or not set(links) <= {row['link'] for row in records}:
        raise ValueError('Inner links must be unique original collision links')
    if not np.isfinite(margin_m) or margin_m <= 0:
        raise ValueError('Inner margin must be finite and positive')
    audit = []
    for row in records:
        if row['link'] not in links:
            continue
        spheres = np.asarray(row['spheres'])
        geometries = [geometry for geometry in model.geometries if geometry['link'] == row['link']]
        clearance = np.stack([sphere_clearances(geometry, spheres[:, :3]) for geometry in geometries]).max(axis=0)
        slack = clearance - spheres[:, 3]
        audit.append(dict(link=row['link'],spheres=len(spheres),minimum_clearance_m=float(slack.min()),
                          violations=int((slack < margin_m - 1e-10).sum())))
    return dict(certified=all(row['violations'] == 0 for row in audit),links=list(links),margin_m=margin_m,
                audit=audit,scope='Each ball lies inside one original collision solid in its owning link frame. '
                'Closed mesh: inside center plus minimum distance to all source triangles; float64, not interval arithmetic. '
                'Containment persists under every rigid link transform; no moving-neighbor support assumed.')


def require_accepted_bundle(model, records, manifest, directory):
    directory = Path(directory)
    certificate = json.loads((directory/'certificate.json').read_text())
    quality = json.loads((directory/'quality.json').read_text())['summary']
    links = manifest['parameters'].get('inner_links', [])
    if links:
        checked = validate_inner(model, records, links, manifest['parameters']['inner_margin_m'])
        if not checked['certified'] or not certificate.get('policy_certified'):
            raise ValueError('Grasping-link containment or mixed policy certificate failed')
        if quality['outer_exposed_surface_misses'] or quality['outer_solid_misses']:
            raise ValueError('Observed misses outside explicitly inscribed grasping links')
    elif not certificate['certified'] or quality['exposed_surface_misses'] or quality['solid_misses']:
        raise ValueError('Observed exposed surface/solid misses or uncertified outer model')
