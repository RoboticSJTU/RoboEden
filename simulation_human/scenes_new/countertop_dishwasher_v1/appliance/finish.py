"""Render skins for the dish stand; dimensions follow the URDF contact surfaces."""

import numpy as np
import trimesh as tm
from PIL import Image
from slides import slide_parts
from upper import FASCIA_WIDTH, SIDE_POST_X
from trimesh.visual.material import PBRMaterial


def material(name, rgb, metallic, roughness, texture=None):
    return PBRMaterial(
        name=name,
        baseColorFactor=[*rgb, 255],
        metallicFactor=metallic,
        roughnessFactor=roughness,
        baseColorTexture=texture,
    )


def timber():
    # Continuous longitudinal grain, including broad growth rings and fine pores.
    y, x = np.mgrid[0:256, 0:1024] / np.array([256, 1024])[:, None, None]
    phase = (
        2
        * np.pi
        * (
            14 * y
            + 0.28 * np.sin(2 * np.pi * x)
            + 0.30 * np.sin(2 * np.pi * (2 * y + x))
            + 0.10 * np.cos(2 * np.pi * (3 * x - y))
        )
    )
    rng = np.random.default_rng(401)
    tone = (
        5 * np.cos(phase)
        - 14 * np.maximum(np.cos(phase), 0) ** 9
        + 2 * np.cos(phase * 4)
        + rng.normal(0, 1.1, x.shape)
    )
    pixels = np.clip(np.array([176, 115, 75]) + tone[:, :, None], 0, 255).astype(
        "uint8"
    )
    return material("Oiled cherry", [255] * 3, 0.03, 0.37, Image.fromarray(pixels))


def rounded(size, center, r):
    sphere = tm.creation.icosphere(subdivisions=2, radius=r)
    corners = tm.creation.box(np.array(size) - 2 * r).vertices
    mesh = tm.convex.convex_hull(np.vstack([sphere.vertices + c for c in corners]))
    return mesh.apply_translation(center)


def tube(points, r):
    # Sweep a circle along a planar bent centreline without segmented elbow seams.
    p = np.array(points)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.eye(3)[np.argmin(np.ptp(p, axis=0))]
    b = np.cross(t, n)
    b /= np.linalg.norm(b, axis=1)[:, None]
    a = 2 * np.pi * np.arange(16) / 16
    vertices = p[:, None, :] + r * (
        n * np.cos(a)[:, None] + b[:, None, :] * np.sin(a)[None, :, None]
    )
    faces = []
    for i in range(len(p) - 1):
        for j in range(len(a)):
            k = (j + 1) % len(a)
            lo = i * len(a)
            hi = lo + len(a)
            faces.extend([(lo + j, lo + k, hi + j), (lo + k, hi + k, hi + j)])
    mesh = tm.Trimesh(vertices.reshape(-1, 3), faces, process=False)
    mesh.fix_normals()
    return mesh


def arch(x, a, b, bottom, top, r):
    pts = [(x, a, bottom)]
    for cy, angles in [
        (a + r, np.linspace(np.pi, np.pi / 2, 10)),
        (b - r, np.linspace(np.pi / 2, 0, 10)),
    ]:
        pts.extend((x, cy + r * np.cos(t), top - r + r * np.sin(t)) for t in angles)
    return [*pts, (x, b, bottom)]


def pan():
    # A single pressed shell: flat base, radiused corners, tapered wall and rolled lip.
    loops = []
    for w, d, z in [
        (0.171, 0.124, -0.004),
        (0.174, 0.127, -0.001),
        (0.175, 0.129, 0.027),
        (0.175, 0.129, 0.029),
        (0.174, 0.128, 0.030),
        (0.172, 0.126, 0.029),
        (0.170, 0.124, 0.009),
        (0.166, 0.120, 0.004),
    ]:
        pts = []
        r = 0.014
        for sx, sy, start in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
            for t in np.deg2rad(np.linspace(start, start + 90, 10)):
                pts.append(
                    (sx * (w - r) + r * np.cos(t), sy * (d - r) + r * np.sin(t), z)
                )
        loops.append(pts)
    n = len(loops[0])
    faces = []
    for i in range(len(loops) - 1):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            faces.extend([(a, b, a + n), (b, b + n, a + n)])
    for j in range(1, n - 1):
        faces.extend(
            [
                (0, j + 1, j),
                (
                    (len(loops) - 1) * n,
                    (len(loops) - 1) * n + j,
                    (len(loops) - 1) * n + j + 1,
                ),
            ]
        )
    return tm.Trimesh(np.vstack(loops), faces, process=False)


def export_skins(folder, shapes=False):
    coat = material("Warm porcelain enamel", [225, 218, 194], 0.22, 0.28)
    steel = material("Satin stainless", [164, 170, 166], 0.70, 0.32)
    rubber = material("Silicone", [78, 72, 63], 0.03, 0.83)
    if shapes:
        coat = material("Lilac porcelain", [193, 170, 205], 0.12, 0.36)
        wood = material("Plum satin", [147, 102, 139], 0.08, 0.40)
    else:
        wood = timber()
    for fixed, name in [(True, "stand_frame"), (False, "lower_tray")]:
        groups = {}

        def add(mesh, mat):
            groups.setdefault(mat.name, (mat, []))[1].append(mesh)

        def block(size, p, r, mat):
            add(rounded(size, p, r), mat)

        def rod(points, r, mat):
            add(tube(points, r), mat)

        def pin(x, y, z):
            s = tm.creation.icosphere(subdivisions=2, radius=1)
            s.apply_scale([0.0028, 0.0012, 0.0028])
            s.apply_translation([x, y, z])
            add(s, steel)

        if fixed:
            for x in (-SIDE_POST_X, SIDE_POST_X):
                rod(arch(x, -0.138, 0.138, 0.006, 0.202, 0.019), 0.0065, coat)
                for y in (-0.138, 0.138):
                    block([0.022, 0.022, 0.011], [x, y, 0.0055], 0.004, rubber)
                block([0.012, 0.284, 0.020], [x, 0, 0.19], 0.005, coat)
            for y in (-0.138, 0.138):
                block(
                    [FASCIA_WIDTH, 0.012, 0.022],
                    [0, y, 0.191],
                    0.0058,
                    wood if y < 0 else coat,
                )
                if y < 0:
                    for x in (-0.178, 0.178):
                        pin(x, y - 0.006, 0.191)
            from upper import add_visuals

            add_visuals(add, coat, material, shapes)
        else:
            add(
                pan(),
                material("Buttercream pan", [236, 218, 164], 0.10, 0.40)
                if shapes
                else coat,
            )
            for y in (-0.095, -0.029, 0.029, 0.095):
                rod([(-0.156, y, 0.006), (0.156, y, 0.006)], 0.0035, coat)
            block([0.344, 0.009, 0.031], [0, -0.129, 0.015], 0.0044, wood)
            for x in (-0.16, 0.16):
                pin(x, -0.1335, 0.015)
            if shapes:
                from upper import bow_pull

                rod(bow_pull(), 0.009, wood)
            else:
                for x in (-0.071, 0.071):
                    block([0.016, 0.067, 0.018], [x, -0.156, 0.033], 0.005, steel)
                    block([0.022, 0.009, 0.024], [x, -0.130, 0.026], 0.004, steel)
                block([0.158, 0.020, 0.020], [0, -0.189, 0.033], 0.006, wood)
        for pos, size, finish in slide_parts(fixed):
            block(
                size,
                pos,
                min(0.0018, min(size) * 0.42),
                steel if finish == "steel" else coat,
            )
        sc = tm.Scene()
        for label, (mat, meshes) in groups.items():
            m = tm.util.concatenate(meshes)
            v = m.vertices
            uv = (
                np.column_stack(
                    [v[:, 0] / 0.40 + 0.5, (v[:, 2] + 0.65 * v[:, 1]) / 0.115]
                )
                if mat is wood
                else None
            )
            m.visual = tm.visual.TextureVisuals(uv=uv, material=mat)
            sc.add_geometry(m, geom_name=label)
        sc.export(folder / (name + ".glb"))
