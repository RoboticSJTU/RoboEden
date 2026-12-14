import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
SCENES = {
    "ws001": "Workstation Desk",
    "cd001": "Cabinet & Drawers",
    "ts001": "Cluttered Tabletop",
    "dw001": "Kitchen Counter",
}
# Execution phases are finer-grained than the research stages.
PHASE_LABELS = {
    "capture": "01 · Scene observation",
    "reconstruct": "01 · Scene reconstruction",
    "tasks": "02 · Task imagination",
    "graph": "02 · Multi-task graph and minimization",
    "develop": "03 · Skill learning and verification",
}
PHASES = tuple(PHASE_LABELS)

DEFAULT = {
    "backend": "codex",
    "model": "gpt-6.2-astra",
    "effort": "medium",
    "codex_base_url": "",
    "api_base_url": "",
    "key_env": "ROBOEDEN_API_KEY",
}


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def identifier(s):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,55}", s):
        raise ValueError("Invalid run identifier")
    return s


def settings_file():
    return (
        Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
        / "roboeden/settings.json"
    )


def validate(cfg):
    if set(cfg) != set(DEFAULT) or not all(isinstance(v, str) for v in cfg.values()):
        raise ValueError("Invalid provider settings")
    if (
        cfg["backend"] not in ("codex", "api")
        or not cfg["model"].strip()
        or cfg["effort"] not in ("low", "medium", "high", "xhigh")
    ):
        raise ValueError("Invalid backend, model or effort")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]+", cfg["key_env"]):
        raise ValueError("Expected the name of a credential environment variable")
    for key in ("api_base_url", "codex_base_url"):
        if not cfg[key]:
            continue
        u = urlsplit(cfg[key])
        if (
            not u.hostname
            or u.username
            or u.password
            or u.query
            or u.fragment
            or (
                u.scheme != "https"
                and not (
                    u.scheme == "http"
                    and u.hostname in ("localhost", "127.0.0.1", "::1")
                )
            )
        ):
            raise ValueError(
                "Use HTTPS or a loopback HTTP endpoint, without credentials or query"
            )
        if key == "codex_base_url" and u.hostname not in (
            "chatgpt.com",
            "chat.openai.com",
        ):
            raise ValueError(
                "Native login may only target ChatGPT. Choose API for custom endpoints."
            )
    if cfg["backend"] == "api" and not cfg["api_base_url"]:
        raise ValueError("Custom API requires a Responses-compatible base URL")
    return cfg


def settings():
    path = settings_file()
    return validate(
        {**DEFAULT, **(json.loads(path.read_text()) if path.exists() else {})}
    )


def env():
    paths = [ROOT, *sorted(ROOT.glob("runtime/libraries/*/src"))]
    return dict(
        os.environ,
        ROBOEDEN_ROOT=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )


def scene_dir(scene):
    if scene not in SCENES:
        raise ValueError("Unknown scene")
    return ROOT / "roboeden/simulation/scenes" / scene


def pack_digest(product):
    h = hashlib.sha256()
    for p in sorted(product.rglob("*")):
        if p.is_symlink():
            raise ValueError("Unexpected pack symlink")
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(
                p.relative_to(product).as_posix().encode()
                + b"\0"
                + hashlib.sha256(p.read_bytes()).digest()
            )
    return h.hexdigest()


def select_pack(scene, method, path=None):
    if method == "online" and path:
        raise ValueError("Online-only cannot use a learned pack")
    folder = (
        Path(path).resolve(strict=True)
        if path
        else ROOT / "runtime/packs" / ("online-starter" if method == "online" else scene)
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["format"] != 1
        or scene not in manifest["scenes"]
        or manifest["robot"] != "fr3_real"
        or manifest["method"] != method
    ):
        raise ValueError("Incompatible pack")
    if pack_digest(folder / "product") != manifest["sha256"]:
        raise ValueError("Pack checksum mismatch")
    return folder / "product"


def pconfig(path, cfg, seconds):
    data = {
        "model": cfg["model"],
        "reasoning_effort": cfg["effort"],
        "max_wall_seconds": seconds,
    }
    lines = [f"{k} = {json.dumps(v)}" for k, v in data.items()]
    if cfg["backend"] == "api":
        if not os.environ.get(cfg["key_env"]):
            raise ValueError("Missing credential: " + cfg["key_env"])
        lines += [
            "[provider]",
            "base_url = " + json.dumps(cfg["api_base_url"]),
            "api_key_env = " + json.dumps(cfg["key_env"]),
        ]
    path.write_text("\n".join(lines) + "\n")
