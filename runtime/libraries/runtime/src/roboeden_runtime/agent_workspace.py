"""Copy product sources into a run and bind runtime paths to that copy."""

import argparse
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import tomllib

WORKSPACE = "agent_generated"
_REQUIRED_FILES = (
    "config.toml", "task_planner/run.py", "task_planner/config.toml",
    "task_planner/prompt.md", "task_planner/experience.md",
)

# These are the file-relative resource fields in the runtime schema. Camera
# calibration is robot-package-relative, not relative to the runtime TOML.
_RESOURCE_PATHS = {
    "robot": ("selection", "robot_configs", "package_config"),
    "inference": ("network_source", "network_checkpoints"),
    "simulation": ("scene_package",),
}


def _settings(path):
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported runtime configuration schema: {path}")
    return data


def _relative(target, base):
    return os.path.relpath(target, base)


def _relocate(data, source, output, copy=None):
    for section, keys in _RESOURCE_PATHS.items():
        for key in keys:
            if key in data.get(section, {}):
                target = (source.parent / data[section][key]).resolve()
                if copy is not None and target.is_relative_to(source.parent):
                    target = copy / target.relative_to(source.parent)
                data[section][key] = _relative(target, output.parent)
    return data


def write_runtime_config(path, data, *, exclusive=False):
    # Runtime TOML has flat tables with scalar values and arrays.
    def literal(value):
        if isinstance(value, (str, int, float, bool)):
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        if isinstance(value, list):
            return "[" + ", ".join(map(literal, value)) + "]"
        raise ValueError(f"Unsupported runtime configuration value: {value!r}")

    lines = ["schema_version = 1"]
    for section, values in data.items():
        if section != "schema_version":
            lines += ["", f"[{section}]", *(f"{key} = {literal(value)}" for key, value in values.items())]
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def require_local_package(name, roots, workspace):
    spec = PathFinder.find_spec(name, list(map(str, roots)))
    if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(workspace):
        raise ValueError(f"Application package {name} must come from the selected agent_generated")


def application_paths(data, config, workspace):
    """Resolve Python roots and working directory, allowing only this product copy."""
    application = data["application"]
    roots = [(config.parent / value).resolve(strict=True) for value in application["source_roots"]]
    working = (config.parent / application["working_directory"]).resolve(strict=True)
    if not roots or any(not path.is_relative_to(workspace) or not path.is_dir()
                        for path in [*roots, working]):
        raise ValueError("Application source roots and working directory must be inside the selected agent_generated")
    require_local_package(application["module"].split(".", 1)[0], roots, workspace)
    return roots, working


def validate_binding(config, workspace):
    config = Path(config).resolve(strict=True)
    return application_paths(_settings(config), config, Path(workspace).resolve(strict=True))


def _ignore(directory, names):
    ignored = set()
    for name in names:
        if name in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"} or name.endswith((".egg-info", ".pyc", ".pyo")):
            ignored.add(name)
            continue
        path = Path(directory) / name
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError(f"agent_generated cannot contain symlinks or special files: {path}")
    return ignored


def copy_workspace(source, destination):
    """Publish a self-contained code copy; do not replace an existing work tree."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not source.is_dir() or destination.resolve().is_relative_to(source):
        raise ValueError("Select an agent_generated directory outside the destination")
    if any(not (source / path).is_file() for path in _REQUIRED_FILES):
        raise ValueError(f"Incomplete agent_generated source: {source}")
    config = source / "config.toml"
    data = _settings(config)
    roots, working = application_paths(data, config, source)
    with tempfile.TemporaryDirectory(prefix=".agent-generated-", dir=destination.parent) as scratch:
        copy = Path(scratch) / WORKSPACE
        shutil.copytree(source, copy, ignore=_ignore, symlinks=True)
        final_config = destination / "config.toml"
        _relocate(data, config, final_config, copy=destination)
        data["application"].update(
            source_roots=[str(path.relative_to(source)) for path in roots],
            working_directory=str(working.relative_to(source)),
        )
        write_runtime_config(copy / "config.toml", data)
        validate_binding(copy / "config.toml", copy)
        copy.rename(destination)
    return destination


def bound_settings(workspace, output, deployment=None):
    """Combine deployment settings with the application from the selected copy only."""
    workspace = Path(workspace).resolve(strict=True)
    product = workspace / "config.toml"
    if product.is_symlink():
        raise ValueError("The product configuration must be a local file")
    roots, working = validate_binding(product, workspace)
    data = _relocate(_settings(product), product, output)
    if deployment:
        source = Path(deployment).resolve(strict=True)
        overrides = _relocate(_settings(source), source, output)
        for section, values in overrides.items():
            if section not in {"schema_version", "application"}:
                if section == "robot" and {"selection", "robot_configs", "robot_id"} & values.keys():
                    # Robot selection forms are mutually exclusive, along with their camera overrides.
                    for key in ("selection", "robot_configs", "robot_id", "camera_config"):
                        data["robot"].pop(key, None)
                data.setdefault(section, {}).update(values)
    data["application"] = dict(data["application"],
                               source_roots=[_relative(path, output.parent) for path in roots],
                               working_directory=_relative(working, output.parent))
    return data


def bind_runtime_config(workspace, output, deployment, scene_package=None):
    """Publish a complete run-local config without replacing existing work."""
    data = bound_settings(workspace, output, deployment)
    if scene_package is not None:
        data.setdefault("simulation", {})["scene_package"] = _relative(
            scene_package.expanduser().resolve(strict=True), output.parent
        )
    with tempfile.TemporaryDirectory(prefix=".runtime-config-", dir=output.parent) as scratch:
        draft = Path(scratch) / output.name
        write_runtime_config(draft, data, exclusive=True)
        os.link(draft, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-package", type=Path, help="Explicit reconstructed scene package")
    args = parser.parse_args()
    output = args.output.expanduser().absolute()
    bind_runtime_config(args.workspace.expanduser(), output, args.deployment.expanduser(), args.scene_package)
    print(output)


if __name__ == "__main__":
    main()
