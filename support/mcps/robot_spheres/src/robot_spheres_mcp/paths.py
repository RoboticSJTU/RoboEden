"""Resolve published robot records locally without changing their recorded hashes."""
import json
from pathlib import Path


def robot_folder(location):
    path = Path(location).absolute()
    ancestors = (path, *path.parents)
    # Standalone deployment roots may be nested under robot_configs. Prefer
    # the actual profile owner over its outer deployment directory.
    owner = next((p for p in ancestors if (p / 'robot_config.json').is_file()), None)
    return owner or next((p for p in ancestors if p.parent.name in ('robot_configs','robots')), None)


def local_path(value, location):
    """Resolve record-relative paths; retain rebasing for historical publications."""
    path = Path(value)
    if not path.is_absolute():
        base = Path(location).absolute()
        if base.is_file():
            base = base.parent
        return (base / path).resolve()
    folder = robot_folder(location)
    if folder is not None and path.is_absolute():
        parts = path.parts
        for marker in ('robot_configs','robots'):
            if marker not in parts:continue
            begin=parts.index(marker)+1
            if folder.name not in parts[begin:]:continue
            index=parts.index(folder.name,begin)
            suffix=parts[index+1:]
            if '..' in suffix:raise ValueError('Published robot path escapes its directory')
            return folder.joinpath(*suffix)
    return path


def local_record(value, location):
    if isinstance(value, dict):
        return {str(local_path(k, location)) if k.startswith(('/', './', '../')) else k:
                local_record(v, location) for k, v in value.items()}
    if isinstance(value, list):
        return [local_record(v, location) for v in value]
    if isinstance(value, str) and value.startswith(('/', './', '../')):
        return str(local_path(value, location))
    return value


def read_publication(path):
    """Use the selected snapshot and configured VAMP checkout for explicit rebuilds."""
    from .config import VAMP
    path = Path(path)
    data = local_record(json.loads(path.read_text()), path)
    if data.get('vamp_header'):
        relative = Path(data['vamp_header']).relative_to(data['vamp_source'])
        if '..' in relative.parts:
            raise ValueError('Synchronized header escapes VAMP directory')
        data['vamp_header'] = str(VAMP / relative)
    data['vamp_source'] = str(VAMP)
    return data
