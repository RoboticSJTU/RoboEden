"""Single-writer, scene-local product revisions. Never execute product code on the host."""

import ctypes
import hashlib
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path

import tomllib

from libraries.runtime.src.roboeden_runtime.agent_workspace import (
    _relocate,
    write_runtime_config,
)
from support.task_design.stage3_edge_io import read_json, write_atomic

SEED = Path(__file__).resolve().parents[2] / "stages/task_development/agent_generated"
PROTECTED = tuple(
    "library_mcp/src/action_skills/" + n
    for n in ("controller.py", "automatic_return.py", "automatic_return.toml")
)
IGNORED = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}


def config_at(folder):
    """Deployment paths vary with checkout depth, not with the product revision."""
    source = SEED / "config.toml"
    return _relocate(tomllib.loads(source.read_text()), source, folder / "config.toml")


def snapshot(folder):
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or folder.resolve() != folder.absolute()
    ):
        raise ValueError("Product directory must be a real, local directory")
    files = {}
    for path, dirs, names, fd in os.fwalk(folder):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED and not d.endswith(".egg-info")
        )
        if any(
            stat.S_ISLNK(os.stat(d, dir_fd=fd, follow_symlinks=False).st_mode)
            for d in dirs
        ):
            raise ValueError("Linked product directory")
        for name in names:
            if name.endswith((".pyc", ".pyo")):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Product contains linked or nonregular files")
            with os.fdopen(
                os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd),
                "rb",
            ) as f:
                data = f.read()
            key = str((Path(path) / name).relative_to(folder))
            if key == "config.toml":
                if tomllib.loads(data.decode()) != config_at(folder):
                    raise ValueError(
                        "Deployment binding changed; keep product configuration portable"
                    )
                data = (SEED / key).read_bytes()
            files[key] = (info.st_mode & 0o111, data)
    for key in (
        "config.toml",
        "task_planner/run.py",
        "task_planner/config.toml",
        "task_planner/prompt.md",
        "task_planner/experience.md",
        *PROTECTED,
    ):
        if (
            key not in files
            or key in PROTECTED
            and files[key][1] != (SEED / key).read_bytes()
        ):
            raise ValueError(f"Missing or changed required product boundary: {key}")
    return files


def revision(files):
    manifest = [
        (k, mode, hashlib.sha256(b).hexdigest())
        for k, (mode, b) in sorted(files.items())
    ]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def install(folder, files, *, replace=False):
    """Construct off to the side; Linux atomic exchange leaves no half-updated checkout."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.parent.resolve() != folder.parent.absolute() or folder.is_symlink():
        raise ValueError("Refusing linked checkout path")
    with tempfile.TemporaryDirectory(prefix=".product-", dir=folder.parent) as tmp:
        stage = Path(tmp) / "tree"
        for key, (mode, data) in files.items():
            target = stage / key
            target.parent.mkdir(parents=True, exist_ok=True)
            if key == "config.toml":
                write_runtime_config(target, config_at(folder))
            else:
                target.write_bytes(data)
            target.chmod(0o644 | mode)
        if not replace:
            stage.rename(folder)
            return
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(folder), 2):
            raise OSError(
                ctypes.get_errno(), "Cannot atomically exchange product checkout"
            )


def archive(root, files):
    version = revision(files)
    target = root / "products" / version / "agent_generated"
    if not target.exists():
        install(target, files)
    return version


def load(root, version):
    files = snapshot(root / "products" / version / "agent_generated")
    if revision(files) != version:
        raise ValueError("Shared product revision was modified")
    return files


def head(root):
    pointer = root / "shared-product.json"
    if not pointer.exists():
        write_atomic(pointer, dict(version=archive(root, snapshot(SEED))))
    return read_json(pointer)["version"]


def checkout(root, run):
    version = head(root)
    files = load(root, version)
    path = run / "agent_generated"
    if path.exists():
        if revision(snapshot(path)) != version:
            raise ValueError("Unexpected pre-existing product checkout")
    else:
        install(path, files)
    return version


def merge_text(local, base, upstream):
    if not all(v is not None and b"\0" not in v[1] for v in (local, base, upstream)):
        return None
    if local[0] != upstream[0]:
        return None
    with tempfile.TemporaryDirectory() as temp:
        paths = [Path(temp) / name for name in ("local", "base", "shared")]
        for p, v in zip(paths, (local, base, upstream)):
            p.write_bytes(v[1])
        r = subprocess.run(
            ["git", "merge-file", "-p", *paths], check=False, capture_output=True
        )
        return (local[0], r.stdout) if r.returncode == 0 else None


def combine(local, before, upstream, resolved=()):
    merged = {}
    conflicts = []
    for k in sorted(local.keys() | before.keys() | upstream.keys()):
        ours, old, theirs = local.get(k), before.get(k), upstream.get(k)
        if ours == old:
            value = theirs
        elif theirs == old or ours == theirs:
            value = ours
        else:
            value = merge_text(ours, old, theirs)
            if value is None:
                if k in resolved:
                    value = ours
                else:
                    conflicts.append(k)
        if value is not None:
            merged[k] = value
    return merged, conflicts


def sync(root, job, run, resolution=None):
    latest = head(root)
    base = job["product_base"]
    folder = run / "agent_generated"
    local = snapshot(folder)
    if latest == base:
        return latest
    before, upstream = load(root, base), load(root, latest)
    resolved = (
        job.get("merge_conflict", {}).get(latest, []) if resolution == latest else []
    )
    merged, conflicts = combine(local, before, upstream, resolved)
    if conflicts:
        job["merge_conflict"] = {latest: conflicts}
        dest = run / "product-conflicts" / latest / "shared"
        if not dest.exists():
            install(dest, upstream)
        raise ValueError(
            f"Resolve {conflicts} against product-conflicts/{latest}/shared; then sync_product with resolved_revision={latest}"
        )
    if merged != local:
        install(folder, merged, replace=True)
    job.pop("merge_conflict", None)
    job["product_base"] = latest
    return latest


def promote(root, job, run, tested, *, review_id=None):
    files = snapshot(run / "agent_generated")
    if not tested or tested != job.get("l5_product") or revision(files) != tested:
        raise ValueError("L5 verdict must match the frozen product")
    latest = head(root)
    pointer = root / "shared-product.json"
    publications = read_json(pointer).get("publications", {})
    if review_id in publications:
        receipt = publications[review_id]
        if receipt["tested"] != tested:
            raise ValueError("Publication receipt belongs to a different frozen product")
        return receipt["version"]  # No duplicate merge or rollback if the supervisor died before ack.
    # Retain the exact tested tree even when other verified lanes published meanwhile.
    archive(root, files)
    if latest not in (job["product_base"], tested):
        files, conflicts = combine(
            files, load(root, job["product_base"]), load(root, latest)
        )
        if conflicts:
            raise ValueError(
                f"Publication conflict: {conflicts}. Synchronize, resolve and repeat L5"
            )
    new = archive(root, files)
    if review_id is not None:
        publications[review_id] = {"tested": tested, "version": new}
    # One atomic commit for both the new head and its proof, including across peer publications.
    write_atomic(pointer, dict(version=new, publications=publications))
    return new
