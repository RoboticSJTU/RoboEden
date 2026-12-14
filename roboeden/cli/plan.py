"""Run one original-world deployment. Only the selected run is ever stopped."""

import json
import os
import signal
import subprocess
import sys
import time
from .core import (
    ROOT,
    atomic,
    env,
    identifier,
    pconfig,
    scene_dir,
    select_pack,
    settings,
)


def run(scene, method, task, job_id, *, pack=None, seconds=900, startup=120):
    identifier(job_id)
    if not task.strip() or not 5 <= seconds <= 7200 or not 5 <= startup <= 600:
        raise ValueError("Invalid task or deadline")
    source = select_pack(scene, method, pack)
    job = ROOT / "runs/studio" / job_id
    cfg = settings()
    if cfg["backend"] == "api" and not os.getenv(cfg["key_env"]):
        raise ValueError("Missing credential: " + cfg["key_env"])
    job.mkdir(parents=True, exist_ok=False)
    config = job / "planner.toml"
    pconfig(config, cfg, seconds)
    execution = ROOT / "runs/evaluation" / job_id
    execution.parent.mkdir(parents=True, exist_ok=True)
    if execution.exists():
        raise ValueError("Evaluation already exists")
    e = env()
    e.update(
        ROBOEDEN_PROVIDER_MODE=cfg["backend"],
        ROBOEDEN_PROVIDER_URL=cfg["api_base_url"],
        ROBOEDEN_PROVIDER_KEY_NAME=cfg["key_env"],
        ROBOEDEN_CODEX_BASE_URL=cfg["codex_base_url"],
    )
    desc = dict(
        id=job_id,
        scene=scene,
        method=method,
        task=task,
        pack_digest=json.loads((source.parent / "manifest.json").read_text())["sha256"],
        provider=cfg,
    )

    def state(status, **values):
        atomic(job / "status.json", {**desc, "status": status, **values})

    from roboeden_runtime.agent_workspace import write_runtime_config

    deployment = job / "deployment.toml"
    base = lambda v: os.path.relpath(ROOT / v, job)
    write_runtime_config(
        deployment,
        {
            "schema_version": 1,
            "robot": {
                "selection": base("runtime/robot.toml"),
                "package_config": base("runtime/libraries/config.toml"),
            },
            "inference": {
                "network_source": base("runtime/third_party/GraspGenX"),
                "network_checkpoints": base("runtime/resources/models/graspgenx/release"),
            },
        },
        exclusive=True,
    )
    s = scene_dir(scene)
    args = [
        "--output",
        execution,
        "--agent-generated",
        source,
        "--agent-config",
        deployment,
        "--scene-config",
        s / "config.json",
        "--scene-builder",
        s / "build.py",
        "--robot-selection",
        ROOT / "runtime/robot.toml",
        "--camera-config",
        s / "cameras.json",
        "--initial-joints",
        s / "initial_joints.json",
        "--video-eye",
        "-.48",
        "-1",
        "1.65",
        "--video-target",
        ".35",
        "0",
        ".85",
        "--live-preview",
    ]
    children = []

    def start(module, args, label):
        with (job / (label + ".log")).open("wb") as log:
            p = subprocess.Popen(
                [sys.executable, "-B", "-m", module, *map(str, args)],
                cwd=ROOT,
                env=e,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        children.append(p)
        return p

    def wait_for(test, p, limit):
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            if (job / "stop.request").exists():
                raise InterruptedError("Operator stop")
            if test():
                return
            if p.poll() is not None:
                raise RuntimeError("Process exited before readiness; see job log")
            time.sleep(0.25)
        raise TimeoutError("Deadline reached; no action will be replayed")

    state("starting")
    try:
        host = start("roboeden.stages.deployment.host", args, "host")
        info = execution / "host/host.json"
        wait_for(
            lambda: (
                info.exists() and json.loads(info.read_text()).get("status") == "ready"
            ),
            host,
            startup,
        )
        state("planning")
        planner = start(
            "roboeden_runtime.hosting.planner",
            [
                "--agent-generated",
                execution / "agent_generated",
                "--host-info",
                info,
                "--instruction",
                task,
                "--config",
                config,
                "--output",
                execution / "task",
            ],
            "planner",
        )
        wait_for(lambda: planner.poll() is not None, planner, seconds + 20)
        if planner.returncode:
            raise RuntimeError("Planner failed; inspect planner.log")
        result = json.loads((execution / "task/result.json").read_text())
        wait_for(lambda: host.poll() is not None, host, 35)
        if host.returncode or not (execution / "report.json").is_file():
            raise RuntimeError("Host closeout failed; see host.log")
        state(
            "finished",
            planner_result=result.get("status", "unknown"),
            reason=result.get("reason", ""),
        )
    except BaseException as exc:
        state(
            "stopped"
            if isinstance(exc, (InterruptedError, KeyboardInterrupt))
            else "failed",
            reason=str(exc),
        )
        raise
    finally:
        if children and execution.is_dir():
            (execution / "STOP").touch()
        for p in reversed(children):
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
    return job
