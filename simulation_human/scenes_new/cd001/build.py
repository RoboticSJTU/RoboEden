"""Build the cabinet storage preset without modifying its source assets."""

import json
import math
import os
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from roboeden_sapien import (
    ArticulationConfig,
    ObjectConfig,
    SceneConfig,
    SceneDefinition,
)


def pose(point, yaw_deg=0):
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = point
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def scaled_drawers(source, destination, scale, tiers):
    """Keep a bottom-up prefix of PB003 tiers, then scale the full articulation."""
    tree = ET.parse(source)
    ordered_tiers = ["rose", "lavender", "yellow"]
    if not tiers or tiers != ordered_tiers[: len(tiers)]:
        raise ValueError("Drawer tiers must be contiguous starting at the base.")
    removed = tuple(t + "_" for t in ordered_tiers[len(tiers) :])
    for element in list(tree.getroot()):
        if element.tag in {"link", "joint"} and element.get("name", "").startswith(
            removed
        ):
            tree.getroot().remove(element)

    def multiply(node, attr, factor):
        node.set(
            attr,
            " ".join(
                format(float(v) * factor, ".12g") for v in node.attrib[attr].split()
            ),
        )

    for node in tree.iter("origin"):
        if "xyz" in node.attrib:
            multiply(node, "xyz", scale)
    for mesh in tree.iter("mesh"):
        path = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        mesh.set("filename", os.path.relpath(path, destination.parent))
        mesh.set("scale", mesh.get("scale", "1 1 1"))
        multiply(mesh, "scale", scale)
    for node in tree.iter("box"):
        multiply(node, "size", scale)
    for node in tree.iter("sphere"):
        multiply(node, "radius", scale)
    for joint in tree.findall("joint[@type='prismatic']"):
        for attr in ("lower", "upper"):
            multiply(joint.find("limit"), attr, scale)
    for mass in tree.iter("mass"):
        multiply(mass, "value", scale**3)
    for inertia in tree.iter("inertia"):
        for attr in inertia.attrib:
            multiply(inertia, attr, scale**5)
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def prop_config(root, row, frame, out, geometry):
    """Load a packaged manifest or a color variant from the retained toy catalog."""
    if "manifest" in row:
        source = root / row["manifest"]
        m = json.loads(source.read_text())
        visual, hulls = m["visual_mesh"], m["collision_meshes"]
    else:
        source = root / row["catalog"]
        m = json.loads(source.read_text())[row["model"]]
        visual, hulls = m["variants"][row["variant"]], m["collisions"]
    visual_path = (
        root / row["visual_override"]
        if "visual_override" in row
        else source.parent / visual
    ).resolve(strict=True)
    collision_paths = [(source.parent / p).resolve(strict=True) for p in hulls]
    variant_out = out / "prop_geometry" / row["name"]
    if "mug_body_scale" in row:
        visual_path, collision_paths = geometry["resize_mug"](
            visual_path, collision_paths, row["mug_body_scale"], variant_out
        )
    elif "hook_profile" in row:
        visual_path, collision_paths = geometry["curve_rack"](
            visual_path,
            collision_paths,
            m["pegs"],
            row["hook_profile"],
            variant_out,
        )
    vertices = None
    if profile := row.get("shape_profile"):
        visual_path, collision_paths, vertices = geometry["shaped_prop"](
            visual_path, collision_paths, profile, variant_out
        )
    if finishes := row.get("material_finishes"):
        visual_path = geometry["finish_glb"](
            visual_path, variant_out / "finish.glb", finishes
        )
    body_type = row.get("body_type", "dynamic")
    clearance = 0.0 if body_type == "static" else 0.001
    placement = frame @ pose([*row["xy_m"], clearance], row["yaw_deg"])
    if "T_slot_object" in row:
        mount = np.array(row["T_slot_object"])
        if vertices is not None:
            mount[2, 3] = -np.min(vertices @ mount[2, :3])
        placement = placement @ mount
    density_overrides = {}
    if ballast := row.get("ballast"):
        index = collision_paths.index(
            (source.parent / ballast["collision_mesh"]).resolve()
        )
        density_overrides[index] = ballast["density_kg_m3"]
    return ObjectConfig(
        name=row["name"],
        shape="mesh",
        body_type=body_type,
        T_world_object=placement.tolist(),
        visual_mesh=str(visual_path),
        collision_meshes=[str(path) for path in collision_paths],
        scale=(m.get("scale", 1.0) * row.get("scale", 1.0),) * 3,
        density=m["density_kg_m3"]
        if "density_kg_m3" in m
        else m["density_kg_m3_for_optional_dynamic_load"],
        collision_density_overrides=density_overrides,
        friction=m.get("friction", 0.8),
    )


def create_scene(config_path, output):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text())
    out = Path(output).resolve()
    out.mkdir(exist_ok=True, parents=True)
    table = cfg["table"]
    geometry = runpy.run_path(str(Path(__file__).with_name("geometry.py")))
    geometry.update(
        runpy.run_path(
            str(Path(__file__).resolve().parents[1] / "material_finishes.py")
        )
    )
    if any("shape_profile" in r for r in cfg["props"]) or any(
        f.get("shaped_furniture") for f in cfg["furniture"]
    ):
        geometry.update(
            runpy.run_path(str(Path(__file__).with_name("shape_geometry.py")))
        )
    arts = []
    for item in cfg["furniture"]:
        source = (config_path.parent / item["urdf"]).resolve(strict=True)
        urdf = source
        if item["name"] == "drawers":
            urdf = out / (item["name"] + "_scaled.urdf")
            scaled_drawers(source, urdf, item["scale"], item["tiers"])
        if item.get("shaped_furniture"):
            urdf = geometry["shaped_furniture"](
                urdf,
                out / (item["name"] + "_shaped.urdf"),
                item["name"],
                item["scale"],
                height_factor=item.get("height_factor", 1.0),
            )
        if finishes := item.get("visual_colors"):
            urdf = geometry["finish_furniture"](
                urdf, out / (item["name"] + "_finish.urdf"), finishes
            )
        joints = {
            j.get("name"): 0.0
            for j in ET.parse(urdf).findall("joint")
            if j.get("type") != "fixed"
        }
        for name, value in item.get("initial_joints", {}).items():
            if name not in joints:
                raise ValueError(f"Unknown initial joint: {name}")
            joints[name] = value
        arts.append(
            ArticulationConfig(
                name=item["name"],
                urdf_path=str(urdf),
                T_world_root=pose(item["position_m"], item["yaw_deg"]),
                initial_joints=joints,
                fixed_root=True,
                # All storage joints translate horizontally. Avoid writing
                # redundant zero gravity efforts that keep settled links awake.
                gravity_compensation=False,
                stiffness=0,
                damping=20,
            )
        )
    roots = {
        "world": np.eye(4),
        **{art.name: np.asarray(art.T_world_root) for art in arts},
    }
    frames = {
        name: roots[f["parent"]] @ pose(f["origin_m"])
        for name, f in cfg["prop_frames"].items()
    }
    props = [
        prop_config(config_path.parent, row, frames[row["frame"]], out, geometry)
        for row in cfg["props"]
    ]
    result = SceneDefinition(
        config=SceneConfig(**cfg.get("lighting", {})),
        objects=[
            ObjectConfig(
                name="table",
                shape="box",
                body_type="static",
                half_size=table["half_size_m"],
                color=table["color"],
                T_world_object=pose(table["position_m"]),
            )
        ]
        + props,
        articulations=arts,
    )
    (out / "scene_definition.json").write_text(result.model_dump_json(indent=2) + "\n")
    return result
