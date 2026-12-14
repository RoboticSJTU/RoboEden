"""Author three flat stationery tape rolls in metres, local origin at bottom center."""

import json
from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUTER, BORE, CORE, HEIGHT = 0.023, 0.0125, 0.0137, 0.010
COLORS = {"blue": (72, 154, 191), "graphite": (74, 77, 86), "amber": (218, 145, 66)}


def texture(name, color):
    """Unwrapped kraft liner, winding edges and flush cut end of matte paper tape."""
    h, w = 256, 1024
    y, x = np.mgrid[:h, :w]
    noise = np.random.default_rng(31).normal(0, 1.9, (h, w))
    if name == "winding":
        # V follows the radius. A slight phase shift over a turn reads as a spiral.
        noise += 6 * np.cos(2 * np.pi * (32 * y / h - x / w))
        color = np.array(color) * 0.78 + np.array([242, 234, 212]) * 0.22
    elif name == "core":
        color = [191, 159, 119]
        noise += 5 * np.cos(2 * np.pi * (y / h + 2 * x / w)) ** 15
    else:
        seam = 130 + 9 * y / h + 1.2 * np.sin(y / 5)
        noise -= 28 * np.exp(-(((x - seam) / 2.8) ** 2))
        noise += 12 * np.exp(-(((x - seam - 3) / 2) ** 2))
    image = Image.fromarray(np.clip(color + noise[:, :, None], 0, 255).astype("uint8"))
    if name == "core":
        draw = ImageDraw.Draw(image)
        for offset in (48, 560):
            draw.text(
                (offset, 104),
                "PAPER TAPE   /   10 mm",
                font=ImageFont.load_default(size=32),
                fill=(108, 86, 66),
            )
    return tm.visual.material.PBRMaterial(
        name=name, baseColorTexture=image, metallicFactor=0, roughnessFactor=0.83
    )


def strip(scene, name, profile, material):
    """Revolve an outward-facing (radius, z, texture V) profile with a UV seam."""
    n = 128
    u = np.linspace(0, 1, n + 1)
    a = 2 * np.pi * u
    vertices, uv, faces = [], [], []
    for j, (r, z, v) in enumerate(profile):
        vertices.extend(
            np.column_stack((r * np.cos(a), r * np.sin(a), np.full_like(u, z)))
        )
        uv.extend(zip(u, np.full_like(u, v)))
        if j:
            for k in range(n):
                i = (j - 1) * (n + 1) + k
                faces.extend(((i, i + 1, i + n + 2), (i, i + n + 2, i + n + 1)))
    mesh = tm.Trimesh(vertices, faces, process=False)
    mesh.visual = tm.visual.TextureVisuals(uv=uv, material=material)
    scene.add_geometry(mesh, geom_name=name, node_name=name)


def build():
    # Disjoint convex prisms form a ring; never use a single filled convex hull.
    hull_dir = HERE / "hulls"
    hull_dir.mkdir(exist_ok=True)
    hulls = []
    for i in range(16):
        a, b = 2 * np.pi * np.array([i, i + 1]) / 16
        xy = [
            (r * np.cos(t), r * np.sin(t))
            for r, t in [
                (BORE / np.cos((b - a) / 2), a),
                (BORE / np.cos((b - a) / 2), b),
            ]
            + [(OUTER, t) for t in np.linspace(a, b, 5)]
        ]
        hull = tm.convex.convex_hull([[x, y, z] for x, y in xy for z in (0, HEIGHT)])
        path = hull_dir / f"sector_{i:02}.obj"
        hull.export(path)
        hulls.append("../hulls/" + path.name)
    for name, color in COLORS.items():
        roll = tm.Scene()
        wall, layers, liner = (
            texture(kind, color) for kind in ("wrap", "winding", "core")
        )
        lip = 0.00018
        strip(
            roll,
            "outer_wrap",
            [
                (OUTER - lip, 0, 0),
                (OUTER, lip, 0.02),
                (OUTER, HEIGHT - lip, 0.98),
                (OUTER - lip, HEIGHT, 1),
            ],
            wall,
        )
        strip(
            roll, "upper_layers", [(OUTER - lip, HEIGHT, 1), (CORE, HEIGHT, 0)], layers
        )
        strip(roll, "lower_layers", [(CORE, 0, 0), (OUTER - lip, 0, 1)], layers)
        strip(
            roll,
            "kraft_liner",
            [
                (CORE, HEIGHT, 1),
                (BORE + lip, HEIGHT, 1),
                (BORE, HEIGHT - lip, 0.98),
                (BORE, lip, 0.02),
                (BORE + lip, 0, 0),
                (CORE, 0, 0),
            ],
            liner,
        )
        out = HERE / name
        out.mkdir(exist_ok=True)
        roll.export(out / "roll.glb")
        manifest = {
            "visual_mesh": "roll.glb",
            "collision_meshes": hulls,
            "density_kg_m3": 990,
            "friction": 0.68,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    build()
