"""Discover and verify published VAMP models, without importing native code."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def default_configs() -> Path:
    if value := os.environ.get("ROBOEDEN_ROBOT_CONFIGS"):
        return Path(value).expanduser().resolve()
    from .selection import load_selection
    return load_selection().robot_configs


def repository_root() -> Path:
    """Locate deployment resources independently of the selected robot folder."""
    if value := os.environ.get('ROBOEDEN_ROOT'):
        root=Path(value).expanduser().resolve()
        if not (root/'AGENTS.md').is_file():
            raise ValueError('ROBOEDEN_ROOT must identify a RoboEden checkout')
        return root
    for root in Path(__file__).resolve().parents:
        if (root/'AGENTS.md').is_file() and (root/'runtime/libraries').is_dir():
            return root
    raise ValueError('Set ROBOEDEN_ROOT or pass explicit network resource paths')


def local_path(value: str, directory: Path) -> Path:
    """Rebase published absolute robot_configs paths after moving a checkout."""
    path = Path(value)
    if not path.is_absolute():
        resolved = (directory / path).resolve()
    elif "robot_configs" in path.parts or "robots" in path.parts:
        marker='robot_configs' if 'robot_configs' in path.parts else 'robots'
        tail=path.parts[path.parts.index(marker)+1:]
        if directory.name not in tail:
            raise ValueError(f"Cross-robot path in publication: {value}")
        resolved=directory.joinpath(*tail[tail.index(directory.name)+1:]).resolve()
    else:
        resolved = path.resolve()
    if not resolved.is_relative_to(directory.resolve()):
        raise ValueError(f"Published model file must be inside {directory}: {value}")
    return resolved


@dataclass(frozen=True)
class ModelSpec:
    robot_id: str
    kind: str
    module: str
    class_name: str
    manifest: Path
    header: Path
    joint_names: tuple[str, ...]
    joint_types: tuple[str, ...]
    limits: tuple[tuple[float, float], ...]
    root_link: str
    end_effector: str
    hashes: dict[str, str]
    planning_indices: tuple[int, ...] = ()
    self_filter_extra_margin_m: float = 0.0
    attachment_ignored_links: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.robot_id}/{self.kind}"

    def identity(self) -> dict:
        result = {"key": self.key, "module": self.module, "class_name": self.class_name,
                "joint_names": list(self.joint_names),
                "hashes": {k: v for k, v in self.hashes.items() if k != "profile"}}
        if self.attachment_ignored_links:
            result["attachment_ignored_links"] = list(self.attachment_ignored_links)
        return result


def attachment_ignored_links(profile, urdf):
    """Resolve the configured whole-gripper exception from the model URDF."""
    policy = profile.get("attachment_collision", {})
    if not isinstance(policy, dict) or set(policy) - {"ignore_gripper"}:
        raise ValueError("attachment_collision supports only ignore_gripper")
    enabled = policy.get("ignore_gripper", False)
    if not isinstance(enabled, bool):
        raise ValueError("attachment_collision.ignore_gripper must be a boolean")
    if not enabled:
        return ()
    root = profile.get("gripper_root_link")
    links = {link.attrib["name"] for link in urdf.findall("link")}
    if root not in links:
        raise ValueError("ignore_gripper requires gripper_root_link in the model URDF")
    ignored = {root}
    edges = [(joint.find("parent").attrib["link"], joint.find("child").attrib["link"])
             for joint in urdf.findall("joint")]
    while True:
        children = {child for parent, child in edges if parent in ignored}
        if children <= ignored:
            return tuple(sorted(ignored))
        ignored.update(children)


def discover(robot_configs: str | Path | None = None, *, robot_id=None, model_kind=None) -> dict[str, ModelSpec]:
    requested_robot_id = robot_id
    root = Path(robot_configs).expanduser().resolve() if robot_configs else default_configs()
    if not root.is_dir():
        raise FileNotFoundError(root)
    models = {}
    modules = set()
    for profile_path in sorted(root.glob("*/robot_config.json")):
        if requested_robot_id is not None and profile_path.parent.name != requested_robot_id:
            continue
        directory = profile_path.parent
        profile = json.loads(profile_path.read_text())
        robot_id = profile["robot_id"]
        if robot_id != directory.name:
            raise ValueError(f"robot_id does not match directory: {profile_path}")
        for kind in profile.get("models", {}):
            if model_kind is not None and kind != model_kind:
                continue
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", kind):
                raise ValueError(f"Invalid model kind: {kind}")
            manifest = directory / f"{kind}_vamp.json"
            if not manifest.exists():
                continue  # URDF-only models are not yet published to VAMP.
            data = json.loads(manifest.read_text())
            if data.get("schema_version") != 1:
                raise ValueError(f"Unsupported manifest schema: {manifest}")
            module, cls = data["vamp_module"], data["class_name"]
            if not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in (module, cls)):
                raise ValueError(f"Invalid C++/module identifier: {manifest}")
            if module in modules:
                raise ValueError(f"Duplicate VAMP module: {module}")
            files = {name: local_path(data[name], directory)
                     for name in ("header", "source_urdf", "sphere_urdf", "spheres_json")}
            expected = {"header": data["header_sha256"], "sphere_urdf": data["sphere_urdf_sha256"],
                        "spheres_json": data["spheres_sha256"],
                        "source_urdf": data["validation"]["source_urdf_sha256"]}
            hashes = {name: sha256(path) for name, path in files.items()}
            for name in files:
                if hashes[name] != expected[name]:
                    raise ValueError(f"Published {name} hash mismatch: {manifest}")
            hashes["manifest"] = sha256(manifest)
            hashes["profile"] = sha256(profile_path)
            filter_config = profile.get("pointcloud_self_filter", {})
            extra = float(filter_config.get("global_extra_margin_m", float("nan")))
            if (filter_config.get("schema_version") != 1 or not math.isfinite(extra)
                    or not 0 <= extra <= .015
                    or filter_config.get("models", {}).get(kind, {}).get("spheres_sha256") != hashes["spheres_json"]):
                raise ValueError(f"Missing/stale self-filter configuration: {profile_path}; run robot_spheres_mcp.self_filter")
            urdf = ET.parse(files["source_urdf"]).getroot()
            joints = {j.attrib["name"]: j for j in urdf.findall("joint") if j.attrib["type"] != "fixed"}
            names = tuple(data["joint_order"]["kernel_joint_order"])
            from .joint_coupling import JointCoupling
            coupling = JointCoupling(urdf)
            if len(set(names)) != len(names) or set(names) != set(coupling.independent_names):
                raise ValueError(f"Joint order does not match URDF: {manifest}")
            limits = []
            for name in names:
                limit = joints[name].find("limit")
                if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                    raise ValueError(f"Finite joint limits required: {name}")
                limits.append((float(limit.attrib["lower"]), float(limit.attrib["upper"])))
                if not all(math.isfinite(v) for v in limits[-1]) or limits[-1][0] >= limits[-1][1]:
                    raise ValueError(f"Invalid finite joint limits: {name}")
            children = {j.find("child").attrib["link"] for j in urdf.findall("joint")}
            roots = {link.attrib["name"] for link in urdf.findall("link")} - children
            if len(roots) != 1:
                raise ValueError(f"Expected one URDF root: {manifest}")
            planning_indices = ()
            if kind == "robot" and (directory / "gripper_vamp.json").exists():
                gripper_data = json.loads((directory / "gripper_vamp.json").read_text())
                gripper_names = set(gripper_data["joint_order"]["kernel_joint_order"])
                arm_names = profile["controllable_joint_order"]
                if (set(arm_names) & gripper_names or set(arm_names) | gripper_names != set(names)
                        or len(arm_names) != len(set(arm_names))):
                    raise ValueError(f"Ambiguous arm/gripper joint partition: {profile_path}")
                planning_indices = tuple(names.index(n) for n in arm_names)
            spec = ModelSpec(robot_id, kind, module, cls, manifest, files["header"], names,
                             tuple(joints[n].attrib["type"] for n in names), tuple(limits),
                             roots.pop(), data["build_arguments"]["end_effector"], hashes, planning_indices, extra,
                             attachment_ignored_links(profile, urdf))
            models[spec.key] = spec
            modules.add(module)
    if not models:
        if requested_robot_id is not None:
            raise KeyError(f"No published model for robot {requested_robot_id}, kind {model_kind}")
        raise ValueError(f"No published *_vamp.json models found in {root}")
    return models
