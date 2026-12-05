"""Collision padding from the installed shared package configuration."""
from importlib.resources import files
from numbers import Real
from pathlib import Path
import math
import tomllib


def get_point_radius(config_path=None):
    """Read motion_planning.point_radius_m, in metres, without caching."""
    source = Path(config_path) if config_path is not None else files('roboeden_robot').joinpath('package_config.toml')
    data = tomllib.loads(source.read_text(encoding='utf-8'))
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        raise ValueError('Unsupported packages config schema_version; expected 1')
    try:
        value = data['motion_planning']['point_radius_m']
    except (KeyError, TypeError) as error:
        raise ValueError('Missing motion_planning.point_radius_m in packages config') from error
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError('point radius must be finite and nonnegative, in metres')
    return float(value)


def get_workspace_radius(config_path=None):
    """Read the robot-base collision workspace radius on every preparation."""
    source = Path(config_path) if config_path is not None else files('roboeden_robot').joinpath('package_config.toml')
    data = tomllib.loads(source.read_text(encoding='utf-8'))
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        raise ValueError('Unsupported libraries config schema_version; expected 1')
    try:
        value = data['motion_planning']['workspace_radius_m']
    except (KeyError, TypeError) as error:
        raise ValueError('Missing motion_planning.workspace_radius_m in libraries config') from error
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError('workspace radius must be finite and positive, in metres')
    return float(value)
