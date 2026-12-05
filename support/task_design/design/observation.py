"""The three model-visible inputs at the reconstruction-to-imagination boundary."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


ENDPOINT_STATE = "opposite_joint_limits"


def endpoint_filename(index):
    return f"joint-endpoints-{index}.png"


@dataclass(frozen=True)
class CameraView:
    camera_name: str
    image: Path
    state: str = "initial"


def names(values, *, allow_empty=False):
    if (not isinstance(values, list) or (not values and not allow_empty)
            or any(not isinstance(v, str) or not v.strip() for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("Expected distinct, nonblank names")
    return values


def validate_summary(status, config):
    if not isinstance(status, dict) or set(status) != {"camera_names", "camera_count", "arm_count", "grippers"}:
        raise ValueError("Expected camera and arm counts, camera names and gripper dimensions only")
    cameras = names(status["camera_names"])
    if ("evaluation" in cameras or type(status["camera_count"]) is not int
            or status["camera_count"] != len(cameras)):
        raise ValueError("Camera count must match the public camera list")
    arms, grippers = status["arm_count"], status["grippers"]
    if type(arms) is not int or arms != 1 or not isinstance(grippers, list) or len(grippers) != arms:
        raise ValueError("Expected one arm and one gripper")
    for grip in grippers:
        if not isinstance(grip, dict) or set(grip) != {"max_opening_m", "usable_depth_m"} or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in grip.values()):
            raise ValueError("Expected finite positive gripper dimensions in metres")
    validate_inventory(config)


def validate_inventory(config):
    if not isinstance(config, dict) or set(config) != {"objects"} or not isinstance(config["objects"], list):
        raise ValueError("Expected only an object inventory")
    for obj in config["objects"]:
        if not isinstance(obj, dict) or set(obj) != {"name", "joints"}:
            raise ValueError("Inventory objects contain only a name and joint names")
        names(obj["joints"], allow_empty=True)
    reference_ids(config)  # Also reject collisions in the flat object/joint namespace.


def read_packet(folder, *, allow_legacy=False):
    def read(name):
        return json.loads((folder / name).read_bytes())

    status, config = read("robot_status.json"), read("scene_config.json")
    validate_summary(status, config)
    refs = read("agent_view.json")
    views = []
    count = status["camera_count"]
    articulated = any(obj["joints"] for obj in config["objects"])
    cameras = status["camera_names"]
    expected = [(name, f"view-{i}.png", "initial") for i, name in enumerate(cameras)]
    version = (read("source.json")["schema_version"]
               if allow_legacy and (folder / "source.json").is_file() else None)
    if articulated and version == 2:
        camera = "external" if "external" in cameras else cameras[0]
        expected.append((camera, "joint-endpoints.png", ENDPOINT_STATE))
    elif articulated and version != 1:
        expected.extend((name, endpoint_filename(i), ENDPOINT_STATE) for i, name in enumerate(cameras))
    if not isinstance(refs, list) or len(refs) != len(expected):
        raise ValueError("Incorrect number of initial and joint-reference RGB views")
    for ref, (camera, filename, state) in zip(refs, expected, strict=True):
        entry = {"camera_name": camera, "image": filename}
        if state != "initial":
            entry["state"] = state
        if ref != entry:
            raise ValueError("View order, camera, state or filename does not match")
        path = folder / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing local {state} RGB for {camera}")
        views.append(CameraView(camera, path, state))
    return views, status, config


def sequence_entities(inventory):
    """Joint IDs are scoped for the downstream flat entity registry."""
    return [{"name": obj["name"], "joints": [{"name": f"{obj['name']}__{joint}"} for joint in obj["joints"]]}
            for obj in inventory["objects"]]


def reference_ids(inventory):
    """Use the exact flat names used by sequence generation; never parse or guess aliases."""
    refs = [ref for entity in sequence_entities(inventory)
            for ref in (entity["name"], *(joint["name"] for joint in entity["joints"]))]
    return names(refs, allow_empty=True)
