"""Generate the open countertop dish stand (metres; front is local -Y)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from finish import export_skins
from slides import slide_parts
from upper import FASCIA_WIDTH, SIDE_POST_X

IVORY = "0.91 0.88 0.76 1"
WOOD = "0.54 0.27 0.13 1"
GRAPHITE = "0.23 0.22 0.19 1"


def vec(v):
    return " ".join(f"{x:.8g}" for x in v)


def part(link, shape, attributes, pos, color, rpy=(0, 0, 0)):
    elem = ET.SubElement(link, "collision")
    ET.SubElement(elem, "origin", xyz=vec(pos), rpy=vec(rpy))
    ET.SubElement(ET.SubElement(elem, "geometry"), shape, attributes)


def box(link, pos, size, color=IVORY):
    part(link, "box", {"size": vec(size)}, pos, color)


def rail(link, x, y, z, length, radius, along_x=True):
    angles = (0, np.pi / 2, 0) if along_x else (np.pi / 2, 0, 0)
    part(
        link,
        "cylinder",
        {"radius": str(radius), "length": str(length)},
        (x, y, z),
        IVORY,
        angles,
    )


def make(out, shapes=False):
    root = ET.Element("robot", name="two_tier_dish_stand")
    frame = ET.SubElement(root, "link", name="stand_frame")
    tray = ET.SubElement(root, "link", name="lower_tray")
    inertial = ET.SubElement(tray, "inertial")
    ET.SubElement(inertial, "mass", value="0.65")
    ET.SubElement(
        inertial,
        "inertia",
        ixx="0.004",
        iyy="0.007",
        izz="0.011",
        ixy="0",
        ixz="0",
        iyz="0",
    )
    for x in (-SIDE_POST_X, SIDE_POST_X):
        for y in (-0.138, 0.138):
            box(frame, (x, y, 0.10), (0.012, 0.012, 0.20))
            box(frame, (x, y, 0.005), (0.022, 0.022, 0.01), GRAPHITE)
        box(frame, (x, 0, 0.19), (0.012, 0.284, 0.020))
    for y in (-0.138, 0.138):
        box(frame, (0, y, 0.191), (FASCIA_WIDTH, 0.012, 0.022), WOOD)
    from upper import add_collisions

    add_collisions(frame, out.parent, shapes)
    # Shallow solid drip tray and a raised lip keep bowl feet supported.
    box(tray, (0, 0, 0), (0.348, 0.254, 0.008))
    # Low ribs locate the bowl feet without enclosing the loading area.
    for y in (-0.095, -0.029, 0.029, 0.095):
        rail(tray, 0, y, 0.006, 0.312, 0.0035)
    for x in (-0.172, 0.172):
        box(tray, (x, 0, 0.014), (0.006, 0.256, 0.030))
    for y in (-0.126, 0.126):
        box(tray, (0, y, 0.015), (0.348, 0.007, 0.032), WOOD if y < 0 else IVORY)
    if shapes:
        from upper import bow_pull

        points = np.asarray(bow_pull())
        for a, b in zip(points, points[1:]):
            dx, dy, _ = b - a
            part(
                tray,
                "cylinder",
                {"radius": "0.009", "length": str(np.linalg.norm(b - a))},
                (a + b) / 2,
                WOOD,
                (0, np.pi / 2, np.arctan2(dy, dx)),
            )
        for a in points[1:-1]:
            part(tray, "sphere", {"radius": "0.009"}, a, WOOD)
    else:
        for x in (-0.071, 0.071):
            box(tray, (x, -0.156, 0.033), (0.016, 0.067, 0.018), WOOD)
        box(tray, (0, -0.189, 0.033), (0.158, 0.020, 0.020), WOOD)
    j = ET.SubElement(root, "joint", name="rack_slide", type="prismatic")
    for tag, attrs in [
        ("parent", {"link": "stand_frame"}),
        ("child", {"link": "lower_tray"}),
        ("origin", {"xyz": "0 0 0.047"}),
        ("axis", {"xyz": "0 -1 0"}),
        ("limit", {"lower": "0", "upper": "0.300", "effort": "55", "velocity": "0.18"}),
        ("dynamics", {"damping": "0.6", "friction": "0.12"}),
    ]:
        ET.SubElement(j, tag, attrs)
    for link, fixed in ((frame, True), (tray, False)):
        for pos, size, _ in slide_parts(fixed):
            box(link, pos, size)
    export_skins(out.parent, shapes)
    for link in (frame, tray):
        visual = ET.SubElement(link, "visual")
        ET.SubElement(
            ET.SubElement(visual, "geometry"),
            "mesh",
            filename=link.get("name") + ".glb",
        )
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    make(Path(__file__).with_name("model.urdf"))
