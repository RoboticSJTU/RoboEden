"""Resolve one robot-profile pointer without copying robot identity or parameters."""
from dataclasses import dataclass
import json
from pathlib import Path
import tomllib
from .config import repository_root


@dataclass(frozen=True)
class RobotSelection:
    path: Path
    robot_config: Path
    robot_id: str
    camera_config: str

    @property
    def robot_dir(self):
        return self.robot_config.parent

    @property
    def robot_configs(self):
        return self.robot_dir.parent


def load_selection(path=None):
    """Read project robot.toml, or an explicit run-local robot_config.json snapshot."""
    path=Path(path if path is not None else repository_root()/'runtime/robot.toml').expanduser().resolve(strict=True)
    if path.suffix=='.json':
        profile_path=path
    else:
        data=tomllib.loads(path.read_text())
        if data.get('schema_version')!=1 or set(data)-{'schema_version','robot_config'}:
            raise ValueError('Robot selection must contain only schema_version and robot_config')
        profile_path=(path.parent/data['robot_config']).resolve(strict=True)
    if profile_path.name!='robot_config.json':
        raise ValueError('Robot selection must point to robot_config.json')
    profile=json.loads(profile_path.read_text())
    identity=profile['robot_id']
    if not isinstance(identity,str) or not identity or identity in ('.','..') or Path(identity).name!=identity:
        raise ValueError('Invalid robot identity')
    if profile_path.parent.name!=identity:
        raise ValueError('Robot package identity does not match its directory')
    camera=profile.get('cameras','cameras.json')
    camera_path=(profile_path.parent/camera).resolve(strict=True)
    if not camera_path.is_relative_to(profile_path.parent):
        raise ValueError('Camera configuration must remain inside the selected robot package')
    return RobotSelection(path,profile_path,identity,str(camera_path.relative_to(profile_path.parent)))


def configured_robot(settings, base):
    """Resolve current pointer form; accept explicit legacy run snapshots unchanged."""
    base=Path(base)
    if 'selection' in settings:
        if 'robot_id' in settings or 'robot_configs' in settings:
            raise ValueError('Do not repeat robot identity alongside robot.selection')
        selected=load_selection(base/settings['selection'])
        camera=settings.get('camera_config',selected.camera_config)
        directory=selected.robot_dir
    else:
        identity=settings['robot_id']
        if not isinstance(identity,str) or not identity or identity in ('.','..') or Path(identity).name!=identity:
            raise ValueError('robot_id must be a single directory name')
        directory=(base/settings['robot_configs']/identity).resolve(strict=True)
        manifest=json.loads((directory/'robot_config.json').read_text())
        if manifest.get('robot_id')!=identity:
            raise ValueError('Robot package identity does not match agent config')
        camera=settings.get('camera_config',manifest.get('cameras','cameras.json'))
        selected=RobotSelection(directory/'robot_config.json',directory/'robot_config.json',identity,camera)
    camera_path=(directory/camera).resolve(strict=True)
    if not camera_path.is_relative_to(directory):
        raise ValueError('Camera configuration must remain inside the selected robot package')
    return RobotSelection(selected.path,selected.robot_config,selected.robot_id,str(camera_path.relative_to(directory)))
