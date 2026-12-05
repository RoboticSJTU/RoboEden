"""One immutable shared library tree per campaign; mount it at the original path in every seat."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def manifest(tree):
    entries = {}
    for p in sorted(tree.rglob("*")):
        key = p.relative_to(tree).as_posix()
        if p.is_symlink():
            if not p.resolve(strict=True).is_relative_to(tree.resolve()):
                raise ValueError(f"Library link escapes the dependency snapshot: {key}")
            entries[key] = "link:" + os.readlink(p)
        elif p.is_file():
            with p.open("rb") as f:
                entries[key] = hashlib.file_digest(f, "sha256").hexdigest()
        elif not p.is_dir():
            raise ValueError(f"Unsupported library dependency: {key}")
    return entries


def freeze(root, source):
    target = root / "runtime-pin"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as work:
            staged = Path(work) / "runtime-pin"
            shutil.copytree(
                source,
                staged / "libraries",
                symlinks=True,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    ".git",
                    ".pytest_cache",
                    "build",
                    "*.egg-info",
                ),
            )
            inventory = manifest(staged / "libraries")
            # Read effective inputs twice: never publish a partially changing dependency tree.
            for rel, value in inventory.items():
                p = source / rel
                if p.is_symlink():
                    actual = "link:" + os.readlink(p)
                else:
                    with p.open("rb") as f:
                        actual = hashlib.file_digest(f, "sha256").hexdigest()
                if value != actual:
                    raise ValueError(f"Library changed while freezing: {rel}")
            (staged / "manifest.json").write_text(json.dumps(inventory, sort_keys=True))
            staged.rename(target)
    return target


def mount_source(repo, run, supplied):
    """Only a trusted launch environment may select a supervisor-owned snapshot."""
    pin = Path(supplied)
    base = repo / "runs/task_design"
    if (
        pin.resolve(strict=True) != pin
        or pin.name != "runtime-pin"
        or not pin.is_relative_to(base)
    ):
        raise ValueError("Invalid supervised runtime snapshot")
    state = json.loads((pin.parent / "state.json").read_bytes())
    if not any(j["lane"] == run.name for j in state["jobs"].values()):
        raise ValueError("Snapshot does not own this task lane")
    tree = pin / "libraries"
    if tree.resolve(strict=True) != tree or manifest(tree) != json.loads(
        (pin / "manifest.json").read_bytes()
    ):
        raise ValueError("Runtime dependency snapshot changed")
    return tree
