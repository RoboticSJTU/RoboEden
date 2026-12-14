"""Host-owned versioned scene bundles. A lane sees only its read-only pinned checkout."""

import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from roboeden.stages.skill_learning.edge_io import digest, read_json, write_atomic

MODEL_FILES = {
    "scene.json",
    "model_parameters.json",
    "assets.json",
    "physics_config.json",
}
ASSET_TYPES = {".obj", ".glb", ".stl", ".dae", ".urdf", ".json", ".png", ".jpg", ".mtl"}


def key(name):
    p = Path(name)
    if (
        not name
        or p.is_absolute()
        or p.as_posix() != name
        or ".." in p.parts
        or not (
            name in MODEL_FILES
            or len(p.parts) >= 3
            and p.parts[0] in {"objects", "furnitures", "articulations"}
            and p.suffix.lower() in ASSET_TYPES
        )
    ):
        raise ValueError("Only relative reconstructed model or asset files may change")
    return name


def revision(manifest):
    return sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def archive(root, version):
    return root / "reconstruction" / "versions" / version / "agent_bundle"


def initialize(root, source):
    """Copy the canonical reconstruction delivery once, independently of historical hash lists."""
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        bundle = Path(tmp) / "agent_bundle"
        if not (source / "bundle.json").is_file() or any(
            p.is_symlink() or not (p.is_file() or p.is_dir()) for p in source.rglob("*")
        ):
            raise ValueError("Use a closed regular reconstruction bundle")
        shutil.copytree(source, bundle)
        hashes = {
            str(p.relative_to(bundle)): digest(p)
            for p in bundle.rglob("*")
            if p.is_file() and p != bundle / "sha256.json"
        }
        version = revision(hashes)
        write_atomic(bundle / "sha256.json", hashes)
        dest = archive(root, version)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            bundle.rename(dest)
    return version


def read_edit(stage, name):
    """Walk untrusted input by file descriptor. Never follow links or read special files."""
    fd = os.open(stage, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for component in Path(name).parts[:-1]:
            child = os.open(component, os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(
            os.open(
                Path(name).name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
            ),
            "rb",
        ) as src:
            info = os.fstat(src.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Expected an unlinked regular model file")
            return src.read()
    finally:
        os.close(fd)


def publish(root, run, edit):
    """Create a complete immutable revision; do not mutate hardlinked previous evidence."""
    base = archive(root, edit["base"])
    hashes = read_json(base / "sha256.json")
    with tempfile.TemporaryDirectory(dir=root / "reconstruction") as tmp:
        stage = Path(tmp) / "bundle"
        shutil.copytree(base, stage, copy_function=os.link)
        for name in edit["files"]:
            data = read_edit(run, f"reconstruction-edits/{edit['id']}/{name}")
            if not data:
                raise ValueError(f"Empty model file: {name}")
            if name.endswith(".json"):
                json.loads(data)
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            path.write_bytes(data)
            hashes[name] = sha256(data).hexdigest()
        version = revision(hashes)
        if version == edit["base"]:
            raise ValueError("No reconstruction change to publish")
        write_atomic(stage / "sha256.json", hashes)
        dest = archive(root, version)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            stage.rename(dest)
    return version


def pin(root, run, version):
    parent = run / "scene-models"
    parent.mkdir(exist_ok=True)
    if parent.resolve() != parent or run.resolve() != run:
        raise ValueError("Invalid model checkout")
    dest = parent / "current"
    if dest.is_symlink():
        raise ValueError("Refusing a linked model checkout")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "current"
        shutil.copytree(archive(root, version), stage, copy_function=os.link)
        if not dest.exists():
            stage.rename(dest)
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(dest), 2):
                raise OSError(
                    ctypes.get_errno(), "Cannot atomically switch scene model"
                )
    write_atomic(parent / "revision.json", {"revision": version})
