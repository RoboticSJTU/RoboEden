"""Resolve host-side model settings once per workflow; CLI overrides one field at a time."""

from pathlib import Path
import tomllib

CONFIG = Path(__file__).resolve().parents[4] / "roboeden/services/config/task-design-models.toml"
ROLES = ("imagination", "clarification", "joint_generation",
         "supervisor", "local_sequence", "l5_review", "campaign_root", "replan", "skill", "blocker", "revision", "feasibility", "redesign")
EFFORTS = ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
FIELDS = {"model", "reasoning_effort"}


def add_model_options(parser):
    parser.add_argument("--model-config", type=Path, help="Alternate task-design model policy TOML")
    parser.add_argument("--model", help="Override the configured model for this invocation")
    parser.add_argument("--reasoning-effort", choices=EFFORTS, help="Override the configured reasoning effort")


def _validate(settings, label):
    if not isinstance(settings, dict) or settings.keys() - FIELDS:
        raise ValueError(f"Unexpected fields in model settings: {label}")
    if "model" in settings:
        model = settings["model"]
        if not isinstance(model, str) or not model.removeprefix("codex:") or any(c.isspace() for c in model):
            raise ValueError(f"Invalid model in {label}")
    if "reasoning_effort" in settings and settings["reasoning_effort"] not in EFFORTS:
        raise ValueError(f"Invalid reasoning_effort in {label}; expected one of {EFFORTS}")


def load_models(path=None, *, model=None, reasoning_effort=None):
    with (CONFIG if path is None else Path(path)).open("rb") as stream:
        config = tomllib.load(stream)
    defaults, roles = config.get("defaults"), config.get("roles", {})
    _validate(defaults, "defaults")
    if set(defaults) != FIELDS or set(config) - {"defaults", "roles"}:
        raise ValueError("Expected [defaults] with model and reasoning_effort, plus optional [roles.*]")
    if not isinstance(roles, dict) or roles.keys() - set(ROLES):
        raise ValueError("Unknown model role in config")
    cli = {k: v for k, v in dict(model=model, reasoning_effort=reasoning_effort).items() if v is not None}
    _validate(cli, "CLI")
    for role, settings in roles.items():
        _validate(settings, role)
    return {role: {**defaults, **(roles.get("joint_generation", {}) if role == "local_sequence" else {}), **roles.get(role, {}), **cli} for role in ROLES}


def codex_flags(settings):
    flags = ["-m", settings["model"].removeprefix("codex:")]
    if settings["reasoning_effort"] != "default":
        flags += ["-c", "model_reasoning_effort=" + settings["reasoning_effort"]]
    from roboeden_runtime.provider import flags as provider_flags
    return flags + provider_flags()
