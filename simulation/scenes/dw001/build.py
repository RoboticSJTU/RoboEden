"""Build a repeatable private dish-loading experiment using packaged assets."""

import json
import os
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from roboeden_sapien import ArticulationConfig, ObjectConfig, SceneConfig, SceneDefinition
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_text())


def pose(pos, yaw=0, pitch=0, roll=0):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
    m[:3, 3] = pos
    return m.tolist()


def finished_machine(urdf, output, finishes, recolor):
    """Replace only link visual meshes; rebase the original collision paths."""
    tree = ET.parse(urdf)
    used = set()
    for link in tree.findall("link"):
        for mesh in link.findall(".//mesh"):
            src = (urdf.parent / mesh.attrib["filename"]).resolve(strict=True)
            if mesh in link.findall("visual/geometry/mesh") and src.stem in finishes:
                used.add(src.stem)
                src = recolor(src, output / src.name, finishes[src.stem])
            mesh.set("filename", os.path.relpath(src, output))
    if used != set(finishes):
        raise ValueError(f"Unknown visual mesh finishes: {set(finishes) - used}")
    dst = output / urdf.name
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return dst


def create_scene(config_path, output):
    base = Path(config_path).resolve().parent
    cfg = read(Path(config_path))
    palette = cfg.get("finishes", {})
    if palette:
        recolor = runpy.run_path(str(Path(__file__).resolve().parents[1] / "material_finishes.py"))["finish_glb"]
        out = Path(output).resolve() / "finishes"
    t = cfg["table"]
    offset = np.asarray(cfg.get("world_offset_m", [0, 0, 0]), dtype=float)
    surface = t["center"][2] + t["half_size"][2]
    objects = [
        ObjectConfig(
            name="table",
            body_type="static",
            shape="box",
            half_size=t["half_size"],
            color=t["color"],
            T_world_object=pose(offset + t["center"]),
        )
    ]
    machines = []
    roots = {}
    for name, key in (("dish_stand", "appliance"), ("air_fryer", "air_fryer")):
        a = cfg[key]
        roots[name] = pose(offset + [*a["xy_m"], surface], a["yaw_deg"])
        urdf = (base / a["urdf"]).resolve(strict=True)
        if name in palette:
            urdf = finished_machine(urdf, out / name, palette[name], recolor)
        machines.append(
            ArticulationConfig(
                name=name,
                urdf_path=str(urdf),
                fixed_root=True,
                T_world_root=roots[name],
                initial_joints=a["initial_joints"],
                stiffness=0,
                damping=3,
                # The passive rotary dial is much lighter than either sliding drawer.
                joint_damping={"timer_turn": 0.03} if name == "air_fryer" else {},
            )
        )
    for row in cfg["placements"]:
        spec = cfg[row["kind"]]
        srcdir = base / spec["directory"]
        if row["kind"] in ("plate", "bowl"):
            visual = row["finish"] + ".glb"
            hulls = ["floor.obj"] + [f"rim_{i:02}.obj" for i in range(64 if row["kind"] == "plate" else 32)]
        else:
            visual, hulls = "tart.glb", ["collision.obj"]
        visual_path = (srcdir / visual).resolve(strict=True)
        if row["name"] in palette:
            visual_path = recolor(visual_path, out / (row["name"] + ".glb"), palette[row["name"]])
        scale = spec["scale"]
        anchor = row.get("relative_to")
        angles = (row["yaw_deg"], row.get("pitch_deg", 0), row.get("roll_deg", 0))
        if anchor is not None:
            world_pose = (
                np.asarray(roots[anchor]) @ pose(row["xyz_m"], *angles)
            ).tolist()
        else:
            x, y, dz = row["xyz_m"]
            world_pose = pose(offset + [x, y, surface + dz], *angles)
        objects.append(
            ObjectConfig(
                name=row["name"],
                shape="mesh",
                body_type="dynamic",
                visual_mesh=str(visual_path),
                collision_meshes=[
                    str((srcdir / h).resolve(strict=True)) for h in hulls
                ],
                density=spec["density_kg_m3"],
                scale=(scale,) * 3,
                friction=spec.get("friction", 0.78),
                T_world_object=world_pose,
            )
        )
    return SceneDefinition(config=SceneConfig(**cfg.get("lighting", {})), objects=objects, articulations=machines)
