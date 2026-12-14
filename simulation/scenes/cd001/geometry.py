"""Create scene-local variants of the scanned mugs and procedural rack."""

import numpy as np
import trimesh


def mug_vertices(vertices, body_scale):
    """Scale the bowl about its bottom center and translate the handle rigidly."""
    x, _, z = vertices.T
    pivot = np.array([-0.0175, 0.0, 0.0])
    body = pivot + body_scale * (vertices - pivot)
    # Match the resize displacement at the middle of the two handle mounts.
    handle_mount = np.array([0.027, 0.013, 0.054])
    handle = vertices + (body_scale - 1) * (handle_mount - pivot)
    # The scan has one surface, not a detachable handle. These samples trace
    # the +X wall by height in native scan metres; blend across the fillets.
    wall = np.interp(
        z,
        [0, 0.012, 0.021, 0.032, 0.055, 0.075, 0.089, 0.099, 0.105],
        [0.025, 0.025, 0.023, 0.025, 0.028, 0.030, 0.034, 0.039, 0.039],
    )
    weight = np.clip((x - wall) / 0.008, 0, 1)
    weight = (weight**2 * (3 - 2 * weight))[:, None]
    return body + weight * (handle - body)


def resize_mug(visual, collisions, body_scale, out):
    """Preserve the scan texture and the separate convex pieces around the hole."""
    if not 0 < body_scale <= 1:
        raise ValueError("Mug body scale must be in (0, 1]")
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load_scene(visual, process=False)
    for mesh in scene.geometry.values():
        mesh.vertices = mug_vertices(mesh.vertices, body_scale)
    visual = out / "model.glb"
    scene.export(visual, include_normals=True)
    derived = []
    for path in collisions:
        mesh = trimesh.load_mesh(path)
        # The deformation is nonlinear at the roots; each piece must stay convex.
        mesh.vertices = mug_vertices(mesh.vertices, body_scale)
        destination = out / path.name
        mesh.convex_hull.export(destination)
        derived.append(destination)
    return visual, derived


def hook_rings(peg, profile):
    """Sweep a constant-section rod along a shelf and a tangent quarter turn."""
    run = peg["length_m"] * profile["horizontal_run_scale"]
    bend = profile["bend_radius_m"]
    rise = profile["tip_rise_after_bend_m"]
    radius = profile["diameter_m"] / 2
    bevel = radius * 0.15
    if not (run > 0 and bend > radius > 0 and rise > bevel):
        raise ValueError("Hook requires a positive rod radius, bend clearance and tip")
    anchor = np.array(peg["start_m"])
    radial = np.array(peg["direction"]) * [1, 1, 0]
    radial /= np.linalg.norm(radial)
    up = np.array([0, 0, 1])
    side = np.cross(up, radial)
    theta = np.linspace(0, np.pi / 2, 13)
    # The last two rings bevel the edge of the flat end without widening it.
    x = np.r_[0, run + bend * np.sin(theta), run + bend, run + bend]
    z = np.r_[0, bend * (1 - np.cos(theta)), bend + rise - bevel, bend + rise]
    tangent_angle = np.r_[0, theta, np.pi / 2, np.pi / 2]
    normal = np.outer(np.cos(tangent_angle), up) - np.outer(
        np.sin(tangent_angle), radial
    )
    centers = anchor + np.outer(x, radial) + np.outer(z, up)
    phi = np.arange(24) * (2 * np.pi / 24)
    section = (
        np.outer(np.cos(phi), side) + np.sin(phi)[None, :, None] * normal[:, None, :]
    )
    radii = np.full(len(centers), radius)
    radii[-1] -= bevel
    return centers[:, None, :] + radii[:, None, None] * section


def hook_mesh(rings, material):
    """Join successive rings with outward-facing sides and flat end caps."""
    count, sides, _ = rings.shape
    j = np.arange(sides)
    k = (j + 1) % sides
    strip = np.vstack((np.c_[j, k, k + sides], np.c_[j, k + sides, j + sides]))
    cap = np.c_[np.zeros(sides - 2, dtype=int), j[1:-1], j[2:]]
    faces = np.vstack(
        [strip + i * sides for i in range(count - 1)]
        + [cap[:, ::-1], cap + (count - 1) * sides]
    )
    mesh = trimesh.Trimesh(rings.reshape(-1, 3), faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return mesh


def curve_rack(visual, collisions, pegs, profile, out):
    """Replace only the four pegs; preserve the open throat in collision too."""
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load_scene(visual, process=False)
    replacements = {}
    for peg in pegs:
        name = peg["name"]
        rings = hook_rings(peg, profile)
        scene.geometry[name] = hook_mesh(rings, scene.geometry[name].visual.material)
        # Adjacent convex slices meet on a common ring instead of bridging the hook.
        pieces = []
        for i in range(len(rings) - 1):
            hull = trimesh.convex.convex_hull(rings[i : i + 2].reshape(-1, 3))
            path = out / f"{name}_slice_{i:02d}.obj"
            hull.export(path, digits=15)
            pieces.append(path)
        replacements[f"{name}_collision.obj"] = pieces
    visual = out / "model.glb"
    scene.export(visual, include_normals=True)
    return visual, [
        part for path in collisions for part in replacements.get(path.name, [path])
    ]
