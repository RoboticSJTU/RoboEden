"""Shared collision and visual geometry for the four-bay upper tier (rack frame, m)."""

import xml.etree.ElementTree as ET
import numpy as np
import trimesh as tm

SIDE_POST_X = 0.185
RAIL_Y = 0.042
BAYS = 4
PITCH = 2 * SIDE_POST_X / BAYS
UPRIGHT_RADIUS = 0.00495
SPAN = SIDE_POST_X
FASCIA_WIDTH = 2 * (SPAN + UPRIGHT_RADIUS)
BOUNDARIES = np.linspace(-SPAN, SPAN, BAYS + 1)
CENTERS = (BOUNDARIES[:-1] + BOUNDARIES[1:]) / 2


def body(size, center):
    return tm.creation.box(size).apply_translation(center)


def rod(a, b, r):
    return tm.creation.cylinder(radius=r, sections=24, segment=[a, b])


def bead(center, r):
    return tm.creation.icosphere(subdivisions=2, radius=r).apply_translation(center)


def bow_pull():
    """A bent horizontal bail, with a straight 90 mm central grasp span."""
    left = [
        (-0.078, -0.126),
        (-0.078, -0.151),
        (-0.074, -0.167),
        (-0.063, -0.181),
        (-0.045, -0.190),
    ]
    return [(x, y, 0.033) for x, y in left + [(-x, y) for x, y in reversed(left)]]


def geometry(visual=False, shapes=False):
    for x in BOUNDARIES:
        yield "enamel", rod([x, -0.138, 0.184], [x, 0.138, 0.184], 0.0035)
        # The two feet land on the respective front and rear cradle crests.
        from finish import arch

        # Both skins and contacts follow the same vertical plane at the bay boundary.
        p = arch(x, -RAIL_Y, RAIL_Y, 0.184, 0.289, 0.021)
        if shapes:
            # The wave crests hide the foot. Above each crest leave a straight
            # exposed leg ~46.5 mm tall, then a true 42 mm semicircular crown.
            spring = 0.307 - RAIL_Y
            a = np.linspace(np.pi, 0, 25 if visual else 13)
            p = [(x, -RAIL_Y, 0.184)]
            p.extend((x, RAIL_Y * np.cos(t), spring + RAIL_Y * np.sin(t)) for t in a)
            p.append((x, RAIL_Y, 0.184))
        if visual:
            from finish import tube

            yield "upright", tube(np.asarray(p, dtype=float), UPRIGHT_RADIUS)
        else:
            if not shapes:
                p = [p[0], *p[1:-1:3], p[-2], p[-1]]
            p = [v for i, v in enumerate(p) if not i or not np.allclose(v, p[i - 1])]
            for a, b in zip(p, p[1:]):
                yield "enamel", rod(a, b, UPRIGHT_RADIUS)
            for v in p[1:-1]:
                yield "enamel", bead(v, UPRIGHT_RADIUS)
    for y in (-RAIL_Y, RAIL_Y):
        yield "enamel", body([FASCIA_WIDTH, 2 * UPRIGHT_RADIUS, 0.009], [0, y, 0.1855])
        # End rounding is contained within the outer posts, not a lateral extension.
        xmain = np.linspace(-SPAN, SPAN, BAYS * 20 + 1)
        offsets = UPRIGHT_RADIUS * np.array([0.50, 0.86, 1.0])
        xx = np.r_[-SPAN - offsets[::-1], xmain, SPAN + offsets]
        amplitude = 0.025 if shapes else 0.0165
        rim = 0.1935 + amplitude * (1 + np.cos(2 * np.pi * (xmain + SPAN) / PITCH)) / 2
        end_top = np.array([0.2097, 0.2088, 0.2075])
        end_top += amplitude - 0.0165
        top = np.r_[end_top[::-1], rim, end_top]
        widths = np.full(len(xx), UPRIGHT_RADIUS)
        widths[:3] = UPRIGHT_RADIUS * np.array([0.20, 0.52, 0.87])
        widths[-3:] = widths[:3][::-1]
        bottom = np.full(len(xx), 0.1865)
        bottom[:3] = [0.189, 0.1877, 0.1868]
        bottom[-3:] = bottom[:3][::-1]
        rings = []
        theta = np.arange(24) * 2 * np.pi / 24

        def rounded_sw(v):
            return np.sign(v) * np.abs(v) ** 0.58

        for x, hi, lo, w in zip(xx, top, bottom, widths):
            rings.append(
                np.column_stack(
                    [
                        np.full(len(theta), x),
                        y + w * rounded_sw(np.cos(theta)),
                        (hi + lo) / 2 + (hi - lo) / 2 * rounded_sw(np.sin(theta)),
                    ]
                )
            )
        if visual:
            k = len(theta)
            faces = []
            for i in range(len(rings) - 1):
                for j in range(k):
                    a = i * k + j
                    b = i * k + (j + 1) % k
                    faces.extend([[a, b, b + k], [a, b + k, a + k]])
            last = (len(rings) - 1) * k
            faces.extend([[0, j + 1, j] for j in range(1, k - 1)])
            faces.extend([[last, last + j, last + j + 1] for j in range(1, k - 1)])
            skin = tm.Trimesh(np.vstack(rings), faces, process=False)
            skin.fix_normals()
            yield "saddle", skin
        else:
            for l, r in zip(rings, rings[1:]):
                yield "saddle", tm.convex.convex_hull(np.vstack([l[::2], r[::2]]))
    # Four understated satin-brass inlays in the existing timber lip.
    if visual:
        from finish import rounded

        for c in CENTERS:
            yield "ink", rounded([0.013, 0.002, 0.0032], [c, -0.1438, 0.192], 0.0009)


def add_visuals(add, enamel, material, shapes=False):
    mats = {
        "enamel": enamel,
        "upright": material("Deep eucalyptus satin enamel", [15, 34, 25], 0.16, 0.46),
        "saddle": material("Sage moulded cradle", [113, 145, 127], 0.03, 0.58),
        "ink": material("Brushed champagne index", [214, 186, 129], 0.58, 0.34),
    }
    if shapes:
        mats.update(
            upright=material("Pistachio hoops", [107, 177, 151], 0.12, 0.38),
            saddle=material("Apricot cradle", [230, 164, 93], 0.06, 0.50),
        )
    for mat, m in geometry(True, shapes):
        add(m, mats[mat])


def add_collisions(frame, folder, shapes=False):
    directory = folder / "upper_contact"
    directory.mkdir(exist_ok=True)
    # Identical convex parts repeat across bays. Keep one local mesh per shape.
    paths = {}
    for mat, m in geometry(shapes=shapes):
        if mat == "ink":
            continue
        center = m.bounds.mean(axis=0)
        points = np.unique(np.round(m.vertices - center, 9), axis=0)
        key = tuple(map(tuple, points))
        if key not in paths:
            path = directory / f"hull_{len(paths):03}.obj"
            tm.convex.convex_hull(points).export(path)
            paths[key] = path.relative_to(folder).as_posix()
        col = ET.SubElement(frame, "collision")
        ET.SubElement(col, "origin", xyz=" ".join(f"{v:.9g}" for v in center))
        ET.SubElement(ET.SubElement(col, "geometry"), "mesh", filename=paths[key])
