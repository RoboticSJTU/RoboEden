"""Original desk assets. Model axes are right, away from the user, and up (m)."""

from collections import defaultdict

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont


def solid(outline, layers):
    """Loft convex XY rings; layers contain (height, scale-x, scale-y)."""
    verts = np.vstack(
        [np.c_[outline * [sx, sy], np.full(len(outline), z)] for z, sx, sy in layers]
    )
    n = len(outline)
    faces = [(0, i + 1, i) for i in range(1, n - 1)]
    for j in range(len(layers) - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            faces += [(a, b, b + n), (a, b + n, a + n)]
    top = len(verts) - n
    faces += [(top, top + i, top + i + 1) for i in range(1, n - 1)]
    return tm.Trimesh(verts, faces, process=False)


def slab(w, d, r, layers, xy=(0, 0)):
    ring = []
    for i, (a, b) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 7)
        ring.extend(
            np.c_[a * (w / 2 - r) + r * np.cos(t), b * (d / 2 - r) + r * np.sin(t)]
        )
    return solid(np.array(ring), layers).apply_translation([*xy, 0])


def plate(w, d, h, r, xy=(0, 0), z=0):
    return slab(w, d, r, [(z, 1, 1), (z + h, 1, 1)], xy)


def box(size, center):
    return tm.creation.box(size).apply_translation(center)


class Asset:
    def __init__(self):
        self.parts = defaultdict(list)
        self.textures = []
        self.hulls = []

    def add(self, mesh, color, collider=False):
        self.parts[color].append(mesh)
        if collider:
            self.hulls.append(mesh)

    def face(self, corners, picture):
        mesh = tm.Trimesh(corners, [[0, 1, 2], [0, 2, 3]], process=False)
        mesh.visual = tm.visual.TextureVisuals(
            uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
            material=tm.visual.material.PBRMaterial(
                baseColorTexture=picture, metallicFactor=0, roughnessFactor=0.84
            ),
        )
        self.textures.append(mesh)

    def save(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        sc = tm.Scene()
        for color, parts in self.parts.items():
            mesh = tm.util.concatenate(parts)
            mesh.visual = tm.visual.TextureVisuals(
                material=tm.visual.material.PBRMaterial(
                    baseColorFactor=list(bytes.fromhex(color)) + [255],
                    metallicFactor=0.08,
                    roughnessFactor=0.6,
                )
            )
            sc.add_geometry(mesh, geom_name="finish_" + color)
        for i, part in enumerate(self.textures):
            sc.add_geometry(part, geom_name=f"print_{i}")
        path = folder / "visual.glb"
        sc.export(path)
        hulls = []
        for i, part in enumerate(self.hulls):
            hull = folder / f"hull_{i:02}.obj"
            part.convex_hull.export(hull)
            hulls.append(str(hull))
        return str(path), hulls


def tabletop(wood_rgb=(204, 178, 148), edge="b89473", legs="525457"):
    a = Asset()
    w, d = 1.26, 1.25
    a.add(plate(w, d, 0.035, 0.016, z=-0.035), edge, True)
    # A continuous, deterministic ash grain; modeled under the top print as well.
    rng = np.random.default_rng(321)
    y, x = np.mgrid[:900, :1200]
    phase = y + 5 * np.sin(x / 223 + y / 83) + 1.8 * np.sin(x / 84 - y / 46)
    grain = (
        2.1 * np.sin(phase * 0.41)
        + 2.4 * np.sin(phase * 0.071)
        + rng.normal(0, 1.15, y.shape)
    )
    wood = Image.fromarray(
        np.uint8(np.clip(np.array(wood_rgb) + grain[:, :, None], 0, 255))
    )
    a.face(
        [
            [-0.625, -0.619, 0.00003],
            [0.625, -0.619, 0.00003],
            [0.625, 0.619, 0.00003],
            [-0.625, 0.619, 0.00003],
        ],
        wood,
    )
    for u in (-0.55, 0.55):
        for v in (-0.54, 0.54):
            a.add(box([0.045, 0.045, 0.765], [u, v, -0.4175]), legs, True)
    return a


def landscape(sky=((72, 101, 137), (248, 190, 142)), sun="#ffd596", ridges=None):
    """Original dusk wallpaper with ridgelines, sun and a sparse status bar."""
    w, h = 960, 540
    rgb = np.linspace(*sky, h)[:, None, :]
    im = Image.fromarray(np.repeat(rgb, w, axis=1).astype("uint8"))
    d = ImageDraw.Draw(im)
    d.ellipse((655, 94, 756, 195), fill=sun)
    x = np.arange(w)
    for i, (y, amp, phase, color) in enumerate(
        [
            (295, 48, 0.3, "#b38588"),
            (324, 54, 2, "#8d7586"),
            (365, 40, 4, "#70697e"),
            (391, 47, 1, "#485f71"),
            (460, 43, 2.4, "#314f60"),
        ]
    ):
        ridge = (
            y
            + amp * np.sin(x / 210 + phase)
            + 0.48 * amp * np.cos(x / 88 - phase)
            + 0.16 * amp * np.sin(x / 44)
        )
        d.polygon([(0, h), *zip(x, ridge), (w, h)], fill=ridges[i] if ridges else color)
    d.text(
        (27, 22),
        "FIELD STUDIES    /    06",
        font=ImageFont.load_default(size=17),
        fill="#f1e4d2",
    )
    d.text(
        (27, 44),
        "R I D G E L I N E",
        font=ImageFont.load_default(size=11),
        fill="#eee0cf",
    )
    return im


def monitor(base="555d61", post="737c80", bezel="232c33", wallpaper=None):
    a = Asset()
    a.add(
        slab(
            0.216, 0.157, 0.020, [(0, 0.94, 0.94), (0.005, 1, 1), (0.010, 0.98, 0.98)]
        ),
        base,
        True,
    )
    a.add(box([0.047, 0.030, 0.149], [0, 0.022, 0.081]), post, True)
    # Screen normal points towards -Y. Rotate an XY bezel upright.
    panel = plate(0.535, 0.310, 0.017, 0.008)
    panel.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    panel.apply_translation([0, 0.011, 0.242])
    a.add(panel, bezel, True)
    a.face(
        [
            [-0.260, -0.0063, 0.099],
            [0.260, -0.0063, 0.099],
            [0.260, -0.0063, 0.389],
            [-0.260, -0.0063, 0.389],
        ],
        landscape(**(wallpaper or {})),
    )
    a.add(box([0.010, 0.0006, 0.0012], [0.238, -0.0062, 0.092]), "a3cabc")
    return a


def keyboard(
    case="364951",
    accent="dc996d",
    modifier="c0c9c4",
    main="e8e6d9",
    legend="#34454e",
    accent_legend=None,
    match_print=False,
    rounded=False,
):
    def plastic(srgb):
        if not match_print:
            return srgb
        # The printed atlas is sRGB; glTF solid base-color factors are linear.
        rgb = np.frombuffer(bytes.fromhex(srgb), dtype=np.uint8) / 255
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return bytes(np.uint8(np.rint(linear * 255))).hex()

    a = Asset()
    a.add(
        slab(
            0.304,
            0.108,
            0.008,
            [(0, 0.98, 0.95), (0.003, 1, 1), (0.013, 1, 1), (0.015, 0.99, 0.98)],
        ),
        plastic(case),
        True,
    )
    rows = [
        [("ESC", 1)] + [(c, 1) for c in "1234567890-="] + [("BACK", 2)],
        [("TAB", 1.5)] + [(c, 1) for c in "QWERTYUIOP[]"] + [("\\", 1.5)],
        [("CAPS", 1.75)] + [(c, 1) for c in "ASDFGHJKL;'"] + [("ENTER", 2.25)],
        [("SHIFT", 2.25)] + [(c, 1) for c in "ZXCVBNM,./"] + [("SHIFT", 2.75)],
        [
            ("CTRL", 1.25),
            ("FN", 1.25),
            ("ALT", 1.25),
            ("", 6.25),
            ("ALT", 1.25),
            ("<", 1.25),
            ("v", 1.25),
            (">", 1.25),
        ],
    ]
    # Pack all printed legends in one transparent-free atlas. Each tile covers
    # only the flat face of its own physical keycap.
    tile = 80
    atlas = Image.new("RGB", (16 * tile, 5 * tile))
    dr = ImageDraw.Draw(atlas)
    verts, uv, faces = [], [], []
    step = 0.0194
    for j, row in enumerate(rows):
        cur = -sum(n for _, n in row) * step / 2
        for i, (label, n) in enumerate(row):
            w = n * step - 0.0018
            u, v = cur + n * step / 2, (2 - j) * 0.0198
            cur += n * step
            color = (
                accent
                if label in ("ESC", "ENTER")
                else modifier
                if n > 1 and label
                else main
            )
            a.add(
                slab(
                    w,
                    0.018,
                    0.006 if rounded else 0.002,
                    [(0.015, 1, 1), (0.020, 0.94, 0.92), (0.021, 0.90, 0.87)],
                    (u, v),
                ),
                plastic(color),
            )
            dr.rectangle(
                (tile * i, tile * j, tile * (i + 1) - 1, tile * (j + 1) - 1),
                fill="#" + color,
            )
            dr.text(
                (tile * (i + 0.5), tile * (j + 0.48)),
                label,
                anchor="mm",
                fill=accent_legend if accent_legend and color == accent else legend,
                font=ImageFont.load_default(size=29 if len(label) < 2 else 18),
            )
            k = len(verts)
            for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                verts.append(
                    [
                        u + sx * (0.32 if rounded else 0.40) * w,
                        v + sy * (0.0055 if rounded else 0.0068),
                        0.02103,
                    ]
                )
                uv.append(
                    [
                        (i + (0.02 if sx < 0 else 0.98)) / 16,
                        1 - (j + (0.98 if sy < 0 else 0.02)) / 5,
                    ]
                )
            faces.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]])
    m = tm.Trimesh(verts, faces, process=False)
    m.visual = tm.visual.TextureVisuals(
        uv=uv,
        material=tm.visual.material.PBRMaterial(
            baseColorTexture=atlas, metallicFactor=0, roughnessFactor=0.8
        ),
    )
    a.textures.append(m)
    # One low top envelope covers keys without generating dozens of contacts.
    a.hulls.append(plate(0.292, 0.096, 0.006, 0.004, z=0.015))
    return a


def stand_base(post_radius):
    a = Asset()
    # A low circular foot carries most of the mass. Four coplanar pads give
    # the desk separate contact patches; the post and crown are centered.
    t = np.arange(64) * (2 * np.pi / 64)
    circle = np.column_stack((np.cos(t), np.sin(t)))

    def turned(layers):
        return solid(circle, [(z, radius, radius) for z, radius in layers])

    slate_blue = "354d73"
    pads = tm.creation.cylinder(radius=0.009, height=0.003, sections=12)
    for x in (-0.033, 0.033):
        for y in (-0.033, 0.033):
            a.add(pads.copy().apply_translation([x, y, 0.0015]), "344e50", True)
    a.add(
        turned(
            [
                (0.003, 0.057),
                (0.004, 0.059),
                (0.006, 0.060),
                (0.023, 0.060),
                (0.026, 0.059),
                (0.028, 0.056),
            ]
        ),
        slate_blue,
        True,
    )
    collar = post_radius * (0.012 / 0.0105)
    a.add(
        turned(
            [
                (0.028, collar),
                (0.031, post_radius),
                (0.260, post_radius),
                (0.263, collar),
            ]
        ),
        slate_blue,
        True,
    )
    return a


def stand(post_radius=0.0105):
    a = stand_base(post_radius)
    slate_blue = "354d73"
    # Rounded crown along the band; its broad face supports the band's width.
    # Keep separate convex pieces so the space beside the post stays open.
    a.add(
        slab(
            0.090,
            0.065,
            0.012,
            [
                (0.263, 0.91, 0.91),
                (0.265, 0.98, 0.98),
                (0.268, 1, 1),
                (0.271, 1, 1),
                (0.278, 0.80, 0.98),
                (0.282, 0.56, 0.94),
                (0.284, 0.35, 0.88),
                (0.285, 0.14, 0.77),
            ],
        ),
        slate_blue,
        True,
    )
    return a


def glasses_case():
    a = Asset()

    def section(layers, color):
        a.add(slab(0.156, 0.063, 0.027, layers), color, True)

    section(
        [(0, 0.77, 0.69), (0.004, 0.90, 0.86), (0.012, 1, 1), (0.018, 1, 1)], "75402f"
    )
    section([(0.018, 0.99, 0.99), (0.020, 0.99, 0.99)], "402e2b")
    section(
        [(0.020, 1, 1), (0.029, 0.97, 0.94), (0.039, 0.82, 0.78), (0.043, 0.57, 0.49)],
        "aa6748",
    )
    a.add(plate(0.026, 0.006, 0.004, 0.002, xy=(0, -0.030), z=0.017), "d3b489", True)
    return a


MODELS = {f.__name__: f for f in (tabletop, monitor, keyboard, stand, glasses_case)}
