"""Locate and check a complete Codex runtime without importing the user's profile."""

import json
import os
from pathlib import Path
import shutil
import subprocess

HOST_OVERRIDE = "features.code_mode_host=true"
HELPERS = ("codex-code-mode-host", "codex-exec-server")


def executable(path=None):
    selected = path or shutil.which("codex")
    if selected is None:
        raise ValueError("Codex is not on PATH; install the full Codex CLI distribution on the host")
    return Path(selected).resolve(strict=True)


def stage_binaries(cli):
    """Expose only same-installation executables, not an entire bin or Codex home."""
    paths = [cli]
    manifest = cli.parent.parent / "codex-package.json"
    has_layout = cli.parent.name == "bin" and manifest.is_file()
    for name in HELPERS:
        locations = [cli.with_name(name)]
        if has_layout:
            locations.insert(0, manifest.parent / "codex-resources" / name)
        helper = next((path for path in locations if path.is_file()), None)
        if helper is None:
            raise ValueError(f"{name} is missing beside {cli} or in its bundled resources; "
                             "install the complete matching Codex release")
        if not helper.resolve().is_relative_to(cli.parent.parent):
            raise ValueError(f"{helper} points outside the selected Codex installation")
        paths.append(helper)
    if has_layout:
        if manifest.is_symlink():
            raise ValueError(f"Unsafe Codex package manifest: {manifest}")
        paths.append(manifest)
    return paths


def checked_command(argv, *, label, **kwargs):
    """Run a short, non-interactive startup probe and surface its diagnostic."""
    try:
        result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                timeout=20, **kwargs)
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"{label} timed out before startup") from error
    except OSError as error:
        raise ValueError(f"{label}: {error}") from error
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1200:]
        raise ValueError(f"{label} failed (exit {result.returncode}): {detail}")
    return result.stdout


def config_options(args):
    """Extract Codex configuration flags for the effective feature probe, not the prompt."""
    options = []
    values = iter(args)
    for arg in values:
        if arg == "--":
            break
        if arg in {"-c", "--config", "--enable", "--disable", "-p", "--profile"}:
            value = next(values, None)
            if value is None:
                raise ValueError(f"Missing Codex option value: {arg}")
            options.extend((arg, value))
        elif arg.startswith(("--config=", "--enable=", "--disable=", "--profile=")) or (
            len(arg) > 2 and arg.startswith(("-c", "-p")) and not arg.startswith("--")
        ):
            options.append(arg)
    return options


def check_stage_command(prefix, binaries, options):
    """Probe the same mounts, cwd and Codex profile as the process being launched."""
    for helper in (path for path in binaries[1:] if path.name in HELPERS):
        checked_command([*prefix, str(helper), "--help"], label=helper.name)
    output = checked_command([*prefix, str(binaries[0]), *options, "features", "list"],
                             label="Isolated Codex configuration")
    enabled = next((line.split()[-1] for line in output.splitlines()
                    if line.split()[:1] == ["code_mode_host"]), None)
    if enabled != "true":
        raise ValueError("Isolated Codex requires features.code_mode_host=true. Remove any "
                         "--disable code_mode_host or conflicting managed setting; "
                         "use a Codex release that provides Code Mode.")


def planner_models(home):
    """Require a usable cached model catalog without choosing a fallback model."""
    catalog = home / "models_cache.json"
    try:
        models = json.loads(catalog.read_text())["models"]
        if not isinstance(models, list) or not models or not all(
            isinstance(model, dict) and isinstance(model.get("slug"), str) for model in models
        ):
            raise ValueError("empty or invalid model entries")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Codex model catalog is missing or invalid at {catalog}; "
                         "refresh the model list with the existing host Codex login") from error
    return models


def check_evaluation_runtime():
    """Catch host-side planner prerequisites before starting a simulator."""
    cli = executable()
    checked_command([str(cli), "app-server", "--help"], label="Codex app-server")
    if os.getenv("ROBOEDEN_PROVIDER_MODE") == "api":
        if not os.getenv(os.environ["ROBOEDEN_PROVIDER_KEY_NAME"]):
            raise ValueError("Missing API credential")
        return
    checked_command([str(cli), "login", "status"], label="Host Codex login")
    planner_models(Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")))
