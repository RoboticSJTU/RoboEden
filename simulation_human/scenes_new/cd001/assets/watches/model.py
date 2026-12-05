"""Build two metre-scale Z-up rigid watch packages and render their actual geometry in Blender."""

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

P = argparse.ArgumentParser()
P.add_argument("--preview", type=Path, required=True)
P.add_argument("--assets", type=Path, default=Path(__file__).resolve().parent)
args = P.parse_args(sys.argv[sys.argv.index("--") + 1 :])
args.preview.mkdir(exist_ok=True, parents=True)
pi, sin, cos = math.pi, math.sin, math.cos
S = bpy.context.scene


def material(name, hexcolor, metallic=0, rough=0.4):
    rgb = [int(hexcolor[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    color = tuple(
        v / 12.92 if v < 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb
    ) + (1,)
    m = bpy.data.materials.new(name)
    m.diffuse_color = color
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    for key, v in [("Base Color", color), ("Metallic", metallic), ("Roughness", rough)]:
        shader.inputs[key].default_value = v
    return m


def mesh(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def finish(ob, bevel=0):
    for f in ob.data.polygons:
        f.use_smooth = True
    if bevel:
        mod = ob.modifiers.new("Machined edges", "BEVEL")
        mod.width, mod.segments = bevel, 4
    ob.modifiers.new("Corner normals", "WEIGHTED_NORMAL")
    return ob


def case(name, w, h, r, depth, y, z, mat, bevel=0.35, x=0):
    # Extrude a rounded XZ outline. Straight sidewalls double as lateral pinch lands.
    outline = []
    for sx, sz, base in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
        for i in range(13):
            a = math.radians(base + 90 * i / 12)
            outline.append(
                (x + sx * (w / 2 - r) + r * cos(a), z + sz * (h / 2 - r) + r * sin(a))
            )
    n = len(outline)
    verts = [
        (xx, yy, zz) for yy in [y - depth / 2, y + depth / 2] for xx, zz in outline
    ]
    faces = [list(range(n)), list(range(n, 2 * n))] + [
        (i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)
    ]
    return finish(mesh(name, verts, faces, mat), bevel)


def dial(name, r, y, z, d, mat, x=0, axis=(0, -1, 0), bevel=0.12):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=80, radius=r, depth=d, location=(x, y, z)
    )
    ob = bpy.context.object
    ob.name = name
    ob.rotation_euler = Vector(axis).to_track_quat("Z", "Y").to_euler()
    ob.data.materials.append(mat)
    return finish(ob, bevel)


def lines(name, points, radius, mat):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    for pts in points:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for pt, xyz in zip(sp.points, pts):
            pt.co = (*xyz, 1)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    cu.materials.append(mat)
    return ob


def label(body, x, y, z, height, mat, align="CENTER", stretch=1):
    cu = bpy.data.curves.new(body, "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y = body, height, align, "CENTER"
    cu.space_character = stretch
    ob = bpy.data.objects.new(body, cu)
    bpy.context.collection.objects.link(ob)
    ob.location = (x, y, z)
    ob.rotation_euler.x = pi / 2
    cu.materials.append(mat)


def strap_pt(t, x, d):
    # True normal offsets preserve nominal thickness on the ellipse.
    ny, nz = -cos(t) / a, sin(t) / b
    mag = math.hypot(ny, nz)
    return (x, -a * cos(t) + d * ny / mag, zc + b * sin(t) + d * nz / mag)


def cross_section(t, width, thickness):
    # Rounded edges across both faces, but a broad flat bearing strip inside.
    r = min(0.8, thickness * 0.4)
    pts = []
    for sx, sd, base in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
        for k in range(5):
            u = math.radians(base + 90 * k / 4)
            pts.append(
                strap_pt(
                    t,
                    sx * (width / 2 - r) + r * cos(u),
                    thickness / 2
                    + sd * (thickness / 2 - r)
                    + r * sin(u)
                    + (0 if smart else 0.65),
                )
            )
    return pts


def hull_file(folder, name, points):
    bm = bmesh.new()
    for pt in points:
        bm.verts.new(Vector(pt) * 0.001)
    rv = bmesh.ops.convex_hull(bm, input=list(bm.verts))
    bmesh.ops.delete(
        bm, geom=list(set(rv["geom_unused"] + rv["geom_interior"])), context="VERTS"
    )
    used = [v for v in bm.verts if v.link_faces]
    ids = {v: i + 1 for i, v in enumerate(used)}
    path = folder / (name + ".obj")
    path.write_text(
        "".join("v {:.9f} {:.9f} {:.9f}\n".format(*tuple(v.co)) for v in used)
        + "".join(
            "f " + " ".join(str(ids[v]) for v in f.verts) + "\n" for f in bm.faces
        )
    )
    bm.free()
    return path.name


def strap(folder, mat):
    seg = 128
    rings = [
        cross_section(2 * pi * i / seg, w if smart else 5, th if smart else 1.5)
        for i in range(seg)
    ]
    n = len(rings[0])
    faces = [
        (
            i * n + j,
            ((i + 1) % seg) * n + j,
            ((i + 1) % seg) * n + (j + 1) % n,
            i * n + (j + 1) % n,
        )
        for i in range(seg)
        for j in range(n)
    ]
    ob = mesh(
        "Continuous closed strap", [v for ring in rings for v in ring], faces, mat
    )
    for f in ob.data.polygons:
        f.use_smooth = True
    # No hull spans the aperture. Each piece follows one short arc.
    return [
        hull_file(
            folder,
            f"band_{i // 8:02}",
            [
                strap_pt(2 * pi * k / seg, xx, d)
                for k in (i, i + 8)
                for xx in (-w / 2, w / 2)
                for d in (0, th)
            ],
        )
        for i in range(0, seg, 8)
    ]


def bracelet():
    satin = material("Brushed steel", "ABB5C0", 0.93, 0.31)
    polished = material("Polished steel", "E1E4E3", 0.96, 0.18)
    count = 31
    for j in range(count):
        for xc, width, phase, depth, mat in [
            (-7.05, 6.4, 0, th - 0.45, satin),
            (0, 8.4, 0.5, th, polished),
            (7.05, 6.4, 0, th - 0.45, satin),
        ]:
            vert = [
                strap_pt(2 * pi * (j + phase + k) / count, xc + side * width / 2, d)
                for k in [-0.472, 0, 0.472]
                for side, d in [(-1, 0), (1, 0), (1, depth), (-1, depth)]
            ]
            faces = [(0, 1, 2, 3), (8, 9, 10, 11)] + [
                (k + i, k + (i + 1) % 4, k + 4 + (i + 1) % 4, k + 4 + i)
                for k in [0, 4]
                for i in range(4)
            ]
            finish(mesh("Solid bracelet link", vert, faces, mat), 0.48)
    return satin, polished


def round_midcase():
    # Two shallow flats below the circular bezel give the pads parallel contact.
    angles = [
        2 * pi * i / 120 for i in range(120) if abs(22.2 * cos(2 * pi * i / 120)) < 21.5
    ]
    alpha = math.acos(21.5 / 22.2)
    angles = sorted(angles + [alpha, pi - alpha, pi + alpha, 2 * pi - alpha])
    n = len(angles)
    v = [
        (22.2 * cos(t), yy, zc + 22.2 * sin(t)) for yy in [-49.7, -41.7] for t in angles
    ]
    f = [list(range(n)), list(range(n, 2 * n))] + [
        (i, (i + 1) % n, (i + 1) % n + n, n + i) for i in range(n)
    ]
    return finish(mesh("Round steel case with lateral flats", v, f, satin), 0.75)


def solid_points(ob):
    if ob.name.startswith("Tapered lug"):
        center = sum((v.co for v in ob.data.vertices), Vector((0, 0, 0))) / len(
            ob.data.vertices
        )
        sign = 1 if center.z > zc else -1
        return [
            center + Vector((x, y + sign * 0.48 * z, z))
            for x in (-2.3, 2.3)
            for y in (-3, 3)
            for z in (-6, 6)
        ]
    return [ob.matrix_world @ v.co for v in ob.data.vertices]


def studio(folder, smart):
    floor = material("Limestone", "D8D9D1", rough=0.74)
    bpy.ops.mesh.primitive_plane_add(size=2000, location=(0, 0, -0.1))
    bpy.context.object.data.materials.append(floor)
    S.world.color = (0.38, 0.38, 0.38)

    def light(loc, power, size):
        bpy.ops.object.light_add(type="AREA", location=loc)
        ob = bpy.context.object
        ob.data.energy, ob.data.shape, ob.data.size = power, "DISK", size
        ob.rotation_euler = (
            (Vector((0, 0, 35)) - ob.location).to_track_quat("-Z", "Y").to_euler()
        )

    light((-110, -145, 190), 540000, 145)
    light((120, -80, 95), 230000, 95)
    light((0, 105, 165), 450000, 125)
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    S.camera = cam
    cam.data.type = "ORTHO"
    cam.data.clip_end = 2300
    S.render.engine = "CYCLES"
    S.cycles.samples = 24
    S.cycles.use_denoising = True
    try:
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "OPTIX"
        pref.get_devices()
        if any(d.type == "OPTIX" for d in pref.devices):
            for d in pref.devices:
                d.use = d.type == "OPTIX"
            S.cycles.device = "GPU"
    except (TypeError, RuntimeError):
        pass
    S.render.resolution_percentage = 100
    for view, loc, aim, scale, sx, sy in [
        ("profile", (220, -195, 124), (0, -4, zc), 136, 960, 860),
        ("dial", (29, -230, zc + 18), (0, -45, zc), 56, 600, 600),
    ]:
        cam.location = loc
        cam.rotation_euler = (
            (Vector(aim) - cam.location).to_track_quat("-Z", "Y").to_euler()
        )
        cam.data.ortho_scale = scale
        S.render.resolution_x, S.render.resolution_y = sx, sy
        S.render.filepath = str(
            (folder / f"{view}_{'smart' if smart else 'analog'}.png").resolve()
        )
        bpy.ops.render.render(write_still=True)


for smart in (False, True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    S.world = bpy.data.worlds.new("Studio ambient")
    name = "smart" if smart else "analog"
    folder = args.assets / name
    folder.mkdir(exist_ok=True, parents=True)
    a, b, w, th = (48, 38, 20, 3.6) if smart else (46, 36, 20.5, 4.1)
    zc = b + th
    steel = material("Titanium", "536068", 0.76, 0.28)
    brass = material("Champagne", "DBB479", 0.8, 0.26)
    white = material("Ceramic ivory", "FFF1CA", 0.12, 0.32)
    blue = material("Midnight enamel", "132F40", 0.25, 0.26)
    black = material("Glass black", "101A22", 0.22, 0.17)
    ice = material("Display frost", "E2FBF6", 0.06, 0.28)
    mint = material("Pulse green", "89EDB1", 0.06, 0.28)
    amber = material("Vermilion", "FD7955", 0.13, 0.31)
    band = material(
        "Sea glass elastomer" if smart else "Bracelet pin spine",
        "669F97" if smart else "48525D",
        0,
        0.53,
    )
    pieces = strap(folder, band)
    coll = []
    if smart:
        groove = material("Molded channel", "487F79", 0, 0.57)
        for xx in [-8, 8]:
            lines(
                "Edge channel",
                [[strap_pt(2 * pi * j / 192, xx, th - 0.12) for j in range(193)]],
                0.27,
                groove,
            )
        # Tactile transverse ribs on the outer band only.
        for k in range(29):
            t = 0.68 + k * (2 * pi - 1.36) / 28
            lines(
                "Sport rib", [[strap_pt(t, -6.4, th), strap_pt(t, 6.4, th)]], 0.38, band
            )
        coll.append(case("Titanium housing", 41, 45, 9, 9, -47, zc, steel, 1.15))
        coll.append(case("Raised glass", 39.8, 43.8, 8.4, 1.6, -51.85, zc, black, 0.65))
        coll.append(
            case("Wake key", 1.8, 7, 0.78, 3, -47, zc + 13, steel, 0.45, x=20.5)
        )
        yy = -52.75
        label("PULSE    /    02", -14, yy, zc + 14.7, 2.65, mint, "LEFT")
        label("10:08", -1, yy, zc + 4.6, 12.3, ice)
        lines("Divider", [[(-14, yy, zc - 2.6), (14, yy, zc - 2.6)]], 0.13, steel)
        for i, (rad, frac, col) in enumerate(
            [(5, 0.80, mint), (3.5, 0.64, amber), (2, 0.74, ice)]
        ):

            def arc(lo, hi, rad=rad, yy=yy, zc=zc):
                return [
                    (
                        -9 + rad * cos(lo + (hi - lo) * j / 50),
                        yy,
                        zc - 11 + rad * sin(lo + (hi - lo) * j / 50),
                    )
                    for j in range(51)
                ]

            lines("Track", [arc(0, 2 * pi)], 0.52, steel)
            lines("Progress", [arc(pi / 2, pi / 2 - 2 * pi * frac)], 0.64, col)
        label("72", -1, yy, zc - 9.7, 6.3, ice, "LEFT")
        label("B P M", -0.5, yy, zc - 15.1, 2.1, mint, "LEFT")
    else:
        satin, polished = bracelet()
        for sgn in [-1, 1]:
            for x in [-10, 10]:
                lug = case(
                    "Tapered lug",
                    4.6,
                    12,
                    1.7,
                    6,
                    -41.3,
                    zc + sgn * 19,
                    satin,
                    0.65,
                    x=x,
                )
                # Angle the lug back to follow the bracelet shoulder.
                pts = [v.co.copy() for v in lug.data.vertices]
                for v, p in zip(lug.data.vertices, pts):
                    v.co.y += sgn * 0.48 * (p.z - zc - sgn * 19)
                coll.append(lug)
        coll.append(round_midcase())
        coll.append(dial("Polished bezel", 21.3, -50.0, zc, 2.7, polished, bevel=0.55))
        dial("Chapter ring", 19.55, -51.38, zc, 0.6, steel)
        dial("Dial", 18.95, -51.76, zc, 0.45, blue)
        yy = -52.05

        def polar(t, r, dy=0, yy=yy, zc=zc):
            return (r * sin(t), yy + dy, zc + r * cos(t))

        for i in range(60):
            t = 2 * pi * i / 60
            if i % 5 == 0:
                lines(
                    "Applied hour marker", [[polar(t, 15.7), polar(t, 18)]], 0.48, brass
                )
            else:
                lines("Minute track", [[polar(t, 17.6), polar(t, 18.55)]], 0.15, white)
        label("A S T E R", 0, yy, zc + 7.1, 2.85, white)
        label("AUTOMATIC", 0, yy, zc - 6.7, 1.65, white, stretch=1.15)
        label("FIELD   /   01", 0, yy, zc - 9.1, 1.42, brass)
        for t, r, wide in [
            (2 * pi * (10 + 8 / 60) / 12, 10.5, 0.85),
            (2 * pi * 8 / 60, 14.6, 0.62),
        ]:
            lines(
                "Luminous hand",
                [[polar(t, -1.7, -0.48), polar(t, r, -0.48)]],
                wide,
                brass,
            )
            lines(
                "Lume insert",
                [[polar(t, 2, -1.06), polar(t, r - 1.4, -1.06)]],
                wide * 0.40,
                white,
            )
        t = 2 * pi * 33 / 60
        lines(
            "Sweep seconds", [[polar(t, -3.5, -1.3), polar(t, 15.5, -1.3)]], 0.21, amber
        )
        dial("Hand pin", 0.95, yy - 1.55, zc, 0.65, brass)
        coll.append(
            dial(
                "Offset winding crown",
                2.6,
                -46,
                zc + 10.8,
                4,
                polished,
                x=20.2,
                axis=(1, 0, 0),
                bevel=0.35,
            )
        )
    bpy.context.view_layer.update()
    pieces.extend(
        hull_file(folder, f"case_{i:02}", solid_points(ob)) for i, ob in enumerate(coll)
    )
    # Bake the full model to its runtime axes and units; no camera, floor or light in GLB.
    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = coll[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    model = bpy.context.object
    model.name = name + "_watch"
    model.data.transform(model.matrix_world)
    model.matrix_world = Matrix.Identity(4)
    model.scale = (0.001,) * 3
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(
        filepath=str((folder / "model.glb").resolve()),
        use_selection=True,
        export_yup=False,
        export_animations=False,
    )
    model.scale = (1,) * 3
    spec = {
        "visual_mesh": "model.glb",
        "collision_meshes": pieces,
        "units": "metres",
        "scale": 1,
        "density_kg_m3": 1250 if smart else 1750,
        "friction": 0.85,
        "origin": "Bottom center; Z up, face toward -Y; aperture axis X.",
        "strap_ellipse_mm": [2 * a, 2 * b],
        "case_pinch_width_mm": 41 if smart else 43,
        "pinch_center_m": [0, (-47 if smart else -45.7) * 0.001, zc * 0.001],
    }
    (folder / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")
    studio(args.preview, smart)
