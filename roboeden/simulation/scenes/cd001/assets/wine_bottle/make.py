"""Original tabletop wine bottle, modelled in metres around its vertical axis."""

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
# Radius / elevation, from recessed base to sealed mouth.
PROFILE = [
    (0, 0.0022),
    (0.019, 0.0022),
    (0.024, 0),
    (0.026, 0),
    (0.0274, 0.0014),
    (0.0287, 0.004),
    (0.029, 0.008),
    (0.029, 0.108),
    (0.0288, 0.116),
    (0.0273, 0.123),
    (0.0245, 0.129),
    (0.019, 0.137),
    (0.0142, 0.144),
    (0.0121, 0.149),
    (0.0115, 0.154),
    (0.0115, 0.197),
    (0.013, 0.198),
    (0.013, 0.202),
    (0.0121, 0.2035),
    (0.0121, 0.2075),
    (0.0116, 0.209),
    (0, 0.209),
]


def material(name, rgba, rough, metal=0):
    return trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=rgba, roughnessFactor=rough, metallicFactor=metal
    )


def lathe(points, mat):
    mesh = trimesh.creation.revolve(np.asarray(points), sections=96)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


def artwork():
    image = Image.new("RGB", (800, 656), (236, 223, 191))
    d = ImageDraw.Draw(image)
    ink, gold, plum = (39, 51, 42), (153, 118, 64), (110, 41, 56)
    d.rectangle((15, 15, 784, 640), outline=gold, width=4)
    d.rectangle((23, 23, 776, 632), outline=gold, width=2)

    def label(y, value, font, size, fill):
        d.text(
            (400, y), value, font=ImageFont.truetype(font, size), fill=fill, anchor="mm"
        )

    label(88, "CLOS DU VERGER", "DejaVuSerif.ttf", 67, ink)
    label(152, "V I G N O B L E   D U   C O T E A U", "DejaVuSans.ttf", 20, plum)
    # A small engraved hillside and converging vineyard rows.
    d.line(
        [
            (126, 335),
            (225, 290),
            (310, 296),
            (433, 242),
            (525, 274),
            (630, 246),
            (680, 265),
        ],
        fill=ink,
        width=5,
    )
    for i in range(12):
        d.line([(245 + i * 23, 308 - i * 2), (110 + i * 50, 384)], fill=gold, width=3)
    for x, y in [(321, 288), (345, 280), (361, 274), (558, 258), (579, 254)]:
        d.ellipse((x - 4, y - 29, x + 4, y - 2), fill=ink)
    label(456, "PINOT NOIR", "DejaVuSerif.ttf", 63, plum)
    label(534, "R É S E R V E    •    2 0 2 1", "DejaVuSans.ttf", 26, ink)
    d.line((220, 577, 580, 577), fill=gold, width=2)
    return image


def label_panel():
    # Front is local -X; the paper does not obscure the heel or shoulder.
    a = np.linspace(np.pi - 1.40, np.pi + 1.40, 65)
    verts = [
        [0.02914 * np.cos(t), 0.02914 * np.sin(t), z] for z in (0.027, 0.093) for t in a
    ]
    count = len(a)
    faces = [[i, i + 1, count + i] for i in range(count - 1)] + [
        [i + 1, count + i + 1, count + i] for i in range(count - 1)
    ]
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=[[i / (count - 1), v] for v in (0, 1) for i in range(count)],
        material=trimesh.visual.material.PBRMaterial(
            name="cream paper label",
            baseColorTexture=artwork(),
            metallicFactor=0,
            roughnessFactor=0.84,
        ),
    )
    return mesh


def main():
    scene = trimesh.Scene()
    glass = material("deep olive bottle glass", [36, 63, 34, 255], 0.22, 0.10)
    foil = material("burgundy foil", [103, 28, 42, 255], 0.38, 0.36)
    gold = material("capsule band", [192, 154, 78, 255], 0.4, 0.5)
    scene.add_geometry(lathe(PROFILE, glass), geom_name="bottle")
    scene.add_geometry(label_panel(), geom_name="label")
    scene.add_geometry(
        lathe(
            [
                (0.01162, 0.186),
                (0.01168, 0.197),
                (0.01316, 0.198),
                (0.01316, 0.2022),
                (0.01225, 0.204),
                (0.01225, 0.208),
                (0.0117, 0.2091),
                (0, 0.2091),
            ],
            foil,
        ),
        geom_name="capsule",
    )
    for i, z in enumerate([0.1865, 0.188]):
        scene.add_geometry(
            lathe([(0.01178, z), (0.01178, z + 0.00048)], gold),
            geom_name=f"foil_band_{i}",
        )
    scene.export(ROOT / "model.glb")
    # Independent convex sections preserve the narrow pinch zone above the shoulder.
    sections = [
        [
            (0.027, 0),
            (0.029, 0.004),
            (0.029, 0.114),
            (0.0273, 0.123),
            (0.019, 0.137),
            (0.012, 0.149),
            (0.0115, 0.154),
        ],
        [(0.0115, 0.154), (0.0115, 0.198)],
        [(0.013, 0.198), (0.013, 0.203), (0.012, 0.209)],
    ]
    paths = []
    for i, prof in enumerate(sections):
        v = [
            [r * np.cos(a), r * np.sin(a), z]
            for r, z in prof
            for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)
        ]
        path = ROOT / f"collision_{i}.obj"
        trimesh.convex.convex_hull(np.array(v)).export(path)
        paths.append(path.name)
    info = {
        "visual_mesh": "model.glb",
        "collision_meshes": paths,
        "dimensions_m": [0.0583, 0.0583, 0.2091],
        "body_diameter_m": 0.058,
        "straight_neck_z_m": [0.154, 0.197],
        "bare_neck_diameter_m": 0.023,
        "neck_max_diameter_including_foil_m": 0.0236,
        "density_kg_m3": 950,
        "friction": 0.75,
        "source": "Original parametric sealed wine bottle, original fictional label. No simulated liquid or removable closure.",
    }
    (ROOT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
