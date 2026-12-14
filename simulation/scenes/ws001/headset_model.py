"""A compact, twin-arch portable headset, in the workstation's Y-crown frame."""

from pathlib import Path

import numpy as np
import trimesh as tm


def build(g, out):
    asset = g["Asset"]()
    slate, rubber, honey, cream, metal = (
        "27343c",
        "222a2d",
        "bf6616",
        "e2cf9e",
        "74898c",
    )
    cup_indices = {}

    def pod(sign, width, depth, radius, layers, shift=(0, 0)):
        # Loft in Y/Z. X is the axis between the two external gripping faces.
        mesh = g["slab"](width, depth, radius, layers)
        mesh.vertices = mesh.vertices[:, [2, 0, 1]] * [sign, 1, 1] + [0, *shift]
        mesh.fix_normals()
        return mesh

    for sign, side in ((-1, "L"), (1, "R")):
        pad = pod(
            sign,
            0.040,
            0.036,
            0.009,
            [(0.062, 0.86, 0.85), (0.064, 1, 1), (0.070, 1, 1)],
        )
        shell = pod(
            sign,
            0.039,
            0.036,
            0.007,
            [(0.069, 0.96, 0.96), (0.071, 1, 1), (0.076, 1, 1), (0.078, 0.89, 0.88)],
        )
        asset.add(pad, rubber)
        asset.add(shell, honey)
        cup_indices[side] = len(asset.hulls)
        asset.hulls.append(tm.util.concatenate([pad, shell]).convex_hull)
        # Printed inset grille: a flush detail, not a protruding grasp target.
        for i in range(-2, 3):
            vent = pod(
                sign,
                0.012 - 0.0008 * abs(i),
                0.0012,
                0.0005,
                [(0.07801, 1, 1), (0.07809, 1, 1)],
                shift=(-0.003, i * 0.003),
            )
            asset.add(vent, slate)

        # An off-center, single-sided slider replaces the two stock forks.
        slider = g["slab"](0.0075, 0.009, 0.002, [(0, 1, 1), (0.039, 0.80, 0.90)])
        slider.vertices = slider.vertices[:, [0, 2, 1]] * [1, 1, -1] + [
            sign * 0.074,
            0.013,
            0,
        ]
        slider.fix_normals()
        asset.add(slider, cream, True)
        hinge = pod(
            sign, 0.012, 0.012, 0.004, [(0.070, 1, 1), (0.078, 1, 1)], shift=(0.016, 0)
        )
        asset.add(hinge, slate, True)

    def arch(rx, bottom, top, exponent, thickness, width, color):
        # Flatten the crown slightly. Both arcs have separate collision segments:
        # preserve their opening rather than convexifying across the head space.
        t = np.linspace(-np.pi / 2, np.pi / 2, 65)
        x = rx * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** exponent
        y = bottom + (top - bottom) * np.maximum(np.cos(t), 0) ** exponent
        dx, dy = np.gradient(x), np.gradient(y)
        norm = np.hypot(dx, dy)
        nx, ny = -dy / norm, dx / norm
        rings = np.stack(
            [
                np.column_stack(
                    (
                        x + a * nx * thickness / 2,
                        y + a * ny * thickness / 2,
                        np.full_like(x, b * width / 2),
                    )
                )
                for a, b in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
            ],
            axis=1,
        )
        faces = [(0, 1, 2), (0, 2, 3)]
        for i in range(len(rings) - 1):
            for j in range(4):
                a, b = 4 * i + j, 4 * i + (j + 1) % 4
                faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
        n = 4 * (len(rings) - 1)
        faces += [(n, n + 2, n + 1), (n, n + 3, n + 2)]
        body = tm.Trimesh(rings.reshape(-1, 3), faces, process=False)
        body.fix_normals()
        asset.add(body, color)
        for i in range(0, len(rings) - 1, 4):
            asset.hulls.append(tm.convex.convex_hull(rings[i : i + 5].reshape(-1, 3)))

    arch(0.074, 0.037, 0.140, 0.78, 0.0033, 0.0065, metal)
    arch(0.073, 0.039, 0.121, 0.91, 0.0055, 0.0120, cream)
    for sign in (-1, 1):
        asset.add(
            g["box"]([0.009, 0.014, 0.014], [sign * 0.073, 0.045, 0]), honey, True
        )

    path, hulls = asset.save(out)
    for side, index in cup_indices.items():
        dest = out / (side + "_earpiece.obj")
        Path(hulls[index]).replace(dest)
        hulls[index] = str(dest)
    return path, hulls
