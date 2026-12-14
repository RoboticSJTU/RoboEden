"""Own a production guardian independently of the launching shell or chat."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.skill_learning.edge_io import read_json
from .store import ROOT


PROXY_KEYS = tuple(k for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
                   for k in (name, name.upper()))


def proxy_file(unit, routes):
    """Pass the launcher's routes to this unit only, including on guardian restart."""
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    folder = runtime / "roboeden-supervisor"
    folder.mkdir(mode=0o700, exist_ok=True)
    target = folder / (unit + ".env")
    lines = []
    for key, value in routes.items():
        if any(c in value for c in "\r\n\x00"):
            raise ValueError(f"Invalid multiline routing setting: {key}")
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'{key}="{escaped}"\n')
    # EnvironmentFile keeps proxy URLs (potentially credentials) out of argv,
    # the repository and the experiment archive. Replace atomically with mode 0600.
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
        tmp.writelines(lines)
    os.replace(tmp.name, target)
    return target


def command(root, config, bind, port, interval):
    unit = "roboeden-supervisor-" + sha256(os.fsencode(root)).hexdigest()[:16]
    args = ["systemd-run", "--user", "--collect", "--unit=" + unit,
            "--property=WorkingDirectory=" + str(ROOT), "--property=Restart=on-failure",
            "--property=RestartForceExitStatus=SIGTERM", "--property=RestartSec=5",
            "--property=KillMode=process"]
    # Only non-secret deployment paths may appear in the unit command. Provider
    # credentials belong to the login or user service manager, never argv.
    for key in ("PATH", "ROBOEDEN_ENV_ROOT", "ROBOEDEN_ENV"):
        if key in os.environ:
            args.append(f"--setenv={key}={os.environ[key]}")
    args.extend([sys.executable, "-B", "-u", "-m", "roboeden.stages.skill_learning.supervisor",
                 "serve", str(root), "--bind", bind, "--port", str(port),
                 "--review-seconds", str(interval)])
    if config is not None:
        args.extend(["--model-config", str(Path(config).resolve(strict=True))])
    return unit, args


def start(root, config, bind, port, interval):
    if (root / "pause.request").exists():
        raise ValueError("Campaign is paused; refusing to start")
    if not shutil.which("systemd-run"):
        raise ValueError("No user service manager; use --foreground under a process supervisor")
    unit, args = command(root, config, bind, port, interval)
    active = ["systemctl", "--user", "is-active", "--quiet", unit]
    fresh = subprocess.run(active).returncode != 0
    routes = {k: os.environ[k] for k in PROXY_KEYS if k in os.environ}
    if fresh:
        if routes:
            args.insert(1, "--property=EnvironmentFile=" + str(proxy_file(unit, routes)))
        subprocess.run(args, check=True)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        dashboard, beat = root / "dashboard.json", root / "worker.json"
        if dashboard.is_file() and beat.is_file():
            d, w = read_json(dashboard), read_json(beat)
            if (process_identity(w["pid"]) == w.get("ticks") and w.get("ticks")
                    and process_identity(d["pid"]) == d.get("ticks") and d.get("ticks")
                    and not subprocess.run(active).returncode):
                if fresh and routes:
                    env = (Path("/proc") / str(w["pid"]) / "environ").read_bytes().split(b"\0")
                    missing = [key for key, val in routes.items() if os.fsencode(f"{key}={val}") not in env]
                    if missing:
                        raise RuntimeError("Scheduling worker did not inherit launcher routing: " + ", ".join(missing))
                return f"http://{d['bind']}:{d['port']}/"
        time.sleep(.25)
    raise RuntimeError(f"Guardian was submitted but readiness is unconfirmed. Inspect journalctl --user -u {unit}")
