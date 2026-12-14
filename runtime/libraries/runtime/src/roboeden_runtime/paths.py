"""Explicit project lookup for source deployments, independent of directory depth."""
import os
from pathlib import Path

def repository_root():
    if os.environ.get('ROBOEDEN_ROOT'):
        root = Path(os.environ['ROBOEDEN_ROOT']).expanduser().resolve()
        if not (root / 'AGENTS.md').is_file():
            raise ValueError('ROBOEDEN_ROOT must identify a RoboEden checkout')
        return root
    for root in Path(__file__).resolve().parents:
        if (root / 'AGENTS.md').is_file() and (root / 'runtime/libraries').is_dir():
            return root
    raise RuntimeError('Set ROBOEDEN_ROOT for a wheel deployment')
