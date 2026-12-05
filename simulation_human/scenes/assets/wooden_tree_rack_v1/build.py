"""Build the four-branch wooden rack from the user's 28 cm / 13 cm reference."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent


def beveled_cylinder(radius, height, bevel=0.0007):
    """A flat-ended solid with small bevels, not spherical hook tips."""
    return trimesh.creation.revolve(np.array([
        [0, 0], [radius-bevel, 0], [radius, bevel],
        [radius, height-bevel], [radius-bevel, height], [0, height],
    ]), sections=64)


def build(output=ROOT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parts = []
    brown = [0.26, 0.115, 0.043, 1.0]
    parts.append(('base', beveled_cylinder(0.065, 0.012), brown))
    # Raised tray lip: separate convex sectors preserve the shallow recess.
    rim_sections = 48
    for i in range(rim_sections):
        angles = np.linspace(2*np.pi*i/rim_sections, 2*np.pi*(i+1)/rim_sections, 3)
        vertices = [[r*np.cos(a), r*np.sin(a), z]
                    for r in [0.0625, 0.065] for a in angles for z in [0.011, 0.015]]
        parts.append((f'rim_{i:02d}', trimesh.convex.convex_hull(vertices), brown))
    stem = beveled_cylinder(0.0125, 0.268)
    stem.apply_translation([0, 0, 0.012])
    parts.append(('stem', stem, brown))
    pegs = []
    # Upper opposite branches and lower perpendicular opposite branches.
    # Heights differ slightly, as visible in the perspective reference.
    for i, (azimuth, height, length, tilt) in enumerate([
        (90, 0.224, 0.078, 25), (270, 0.232, 0.078, 25),
        (0, 0.170, 0.060, 40), (180, 0.151, 0.060, 40),
    ], start=1):
        az, el = np.deg2rad([azimuth, tilt])
        direction = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
        start = np.array([0.006*np.cos(az), 0.006*np.sin(az), height])
        peg = beveled_cylinder(0.005, length, bevel=0.0005)
        transform = trimesh.geometry.align_vectors([0, 0, 1], direction)
        transform[:3, 3] = start
        peg.apply_transform(transform)
        name = f'peg_{i}'
        parts.append((name, peg, brown))
        pegs.append(dict(name=name, azimuth_deg=azimuth, upward_tilt_deg=tilt,
                         length_m=length, diameter_m=0.010, start_m=start.tolist(),
                         tip_m=(start+length*direction).tolist(), direction=direction.tolist()))
    scene = trimesh.Scene()
    for name, mesh, color in parts:
        assert mesh.is_watertight and mesh.is_convex and mesh.volume > 0, name
        mesh.export(output / f'{name}_collision.obj')
        if name.startswith('rim_'):
            continue
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name='walnut_brown', baseColorFactor=color, metallicFactor=0.0, roughnessFactor=0.36))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    # One continuous visual ring avoids coincident seam faces between physics sectors.
    rim = trimesh.creation.revolve(np.array([
        [.0625, .011], [.065, .011], [.065, .0146], [.0646, .015],
        [.0629, .015], [.0625, .0146], [.0625, .011],
    ]), sections=192)
    rim.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name='walnut_brown', baseColorFactor=brown, metallicFactor=0.0, roughnessFactor=0.36))
    scene.add_geometry(rim, node_name='rim', geom_name='rim')
    scene.export(output / 'model.glb')
    manifest = dict(
        schema_version=1, visual_mesh='model.glb',
        collision_meshes=[f'{name}_collision.obj' for name, _, _ in parts],
        units='metres', origin='Bottom center of base; +Z up',
        total_height_m=0.280, base_diameter_m=0.130, base_height_m=0.012,
        rim_height_m=0.015, stem_diameter_m=0.025, peg_count=4, pegs=pegs,
        body_type_default='static', density_kg_m3_for_optional_dynamic_load=750, friction=0.7,
        material_appearance='Uniform walnut-brown satin finish; cylindrical post and flat beveled peg ends.',
        contains_mugs=False, contains_other_props=False,
        source='Original procedural geometry modeled from the user-supplied product reference image.',
        dimensions_interpretation='Only 280 mm overall height and 130 mm base diameter are annotated. Stem and peg diameters, branch lengths, angles, azimuths, offsets, and tray rim are proportional estimates from one perspective image, not measured CAD.',
        boundary='Static rack in pb005. No hanging trajectory, loaded rack stability or autonomous task success is established.')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    build(parser.parse_args().output)
