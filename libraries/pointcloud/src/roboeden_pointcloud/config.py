"""Shared package configuration; this module does not initialize CUDA."""
from importlib.resources import files
import math
from numbers import Real
from pathlib import Path
import tomllib


def _radius(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError("voxel radius must be finite and positive, in metres")
    return float(value)


def get_voxel_radius(config_path=None) -> float:
    """Read pointcloud.voxel_radius_m from the shared TOML; no cached values."""
    source = Path(config_path) if config_path is not None else files(__package__).joinpath("package_config.toml")
    config = tomllib.loads(source.read_text(encoding="utf-8"))
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported packages config schema_version; expected 1")
    try:
        value = config["pointcloud"]["voxel_radius_m"]
    except (KeyError, TypeError) as error:
        raise ValueError("Missing pointcloud.voxel_radius_m in packages config") from error
    return _radius(value)
