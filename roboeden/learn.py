"""Checkpointed offline coordinator. Never replay an ambiguous robot action."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from .core import ROOT, atomic, identifier, env, scene_dir, settings, pack_digest
from .relay import stage_environment

PHASES = ("capture", "reconstruct", "tasks", "graph", "develop")


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def receipt(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def verify(files):
    if not files or any(digest(ROOT / p) != h for p, h in files.items()):
        raise ValueError("A pinned handoff changed")


def checked_recording(folder):
    result = read(folder / "result.json")
    if (
        result.get("reconstruction_ready") is not True
        or result.get("status") != "complete"
    ):
        raise ValueError("Capture is incomplete")
    frames = read(folder / "rgbd_manifest.json")["frames"]
    if not frames or result["frames"] != len(frames):
        raise ValueError("Invalid RGB-D delivery")
    for f in frames:
        for filename in (*f["rgb_paths"].values(), *f["depth_paths"].values()):
            p = (folder / filename).resolve(strict=True)
            if not p.is_relative_to(folder) or not p.is_file():
                raise ValueError("Invalid capture frame")
    return [
        folder / x
        for x in (
            "result.json",
            "rgbd_manifest.json",
            "segments.json",
            "deployment/robot.toml",
            "scene_rgb.mp4",
        )
    ]


def checked_bundle(folder):
    b = read(folder / "bundle.json")
    if (
        b.get("schema") != "roboeden-agent-assets-v1"
        or b["world_frame"] != "robot_base"
    ):
        raise ValueError("Invalid reconstructed bundle")
    files = [
        (folder / b[k]).resolve(strict=True)
        for k in ("scene", "catalog", "model_parameters")
    ]
    if any(not p.is_relative_to(folder) for p in files):
        raise ValueError("Bundle reference escapes delivery")
    return [folder / "bundle.json", *files]


def graph_handoff(proposal, design, scene):
    """Carry the verified camera packet and model receipt forward, not a writable catalog."""
    if not read(proposal / "summary.json").get("complete"):
        raise ValueError("Initial task proposal did not complete")
    source = proposal / "imagination" / scene
    if (
        not read(source / "tasks.json")["tasks"]
        or not (source / "response.json").is_file()
    ):
        raise ValueError("No admitted tasks or imagination receipt")
    design.mkdir(exist_ok=False)
    for name in ("observations", "imagination"):
        shutil.copytree(proposal / name / scene, design / name / scene)


def export_product(folder, dest, scene, version):
    from roboeden_runtime.agent_workspace import copy_workspace

    dest.mkdir(exist_ok=False, parents=True)
    product = copy_workspace(folder, dest / "product")
    atomic(
        dest / "manifest.json",
        dict(
            format=1,
            name="Skill & Experience Pack",
            method="learned",
            robot="fr3_real",
            scenes=[scene],
            upstream_revision=version,
            sha256=pack_digest(product),
        ),
    )


def learn(scene, job_id, phase="all", seats=1):
    from .graph import project

    identifier(job_id)
    if not 1 <= seats <= 3:
        raise ValueError("Invalid seat count")
    job = ROOT / "runs/studio" / job_id
    job.mkdir(exist_ok=True, parents=True)
    with (job / "offline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = job / "status.json"
        state = (
            read(file)
            if file.exists()
            else dict(
                id=job_id,
                scene=scene,
                method="offline",
                provider=settings(),
                completed={},
            )
        )
        if state.get("method") != "offline" or state["scene"] != scene:
            raise ValueError("Run belongs to another workflow")
        if state.get("status") in ("running", "failed", "paused"):
            raise ValueError(
                "Unsettled prior stage; inspect evidence before explicit recovery. No automatic replay."
            )
        atomic(file, state)
        for files in state["completed"].values():
            verify(files)
        with stage_environment(state["provider"], env()) as e:
            e["ROBOEDEN_ENV"] = sys.prefix

            def run(*args, input=None):
                subprocess.run(
                    [sys.executable, "-B", *map(str, args)],
                    input=input,
                    text=True,
                    env=e,
                    cwd=ROOT,
                    check=True,
                )

            def stage(role, *args, prompt):
                run("support/functions/desktop_start.py", role, *args, input=prompt)

            r = ROOT / "runs"
            cap = r / "capture" / job_id
            pub = r / "capture_public" / job_id
            demo = r / "simulation_human" / job_id
            rec = r / "reconstruction" / job_id
            recording = cap / "recording"
            bundle = rec / "agent_bundle"
            config = rec / "agent_config.toml"
            design = r / "task_design" / (job_id + "-design")
            proposal = design.with_name(job_id + "-tasks")
            board = design.with_name(job_id + "-board")
            sup = design.with_name(job_id + "-supervisor")
            model = job / "models.toml"
            model.write_text(
                "[defaults]\nmodel = "
                + json.dumps("codex:" + state["provider"]["model"])
                + "\nreasoning_effort = "
                + json.dumps(state["provider"]["effort"])
                + "\n"
            )
            for idx, name in enumerate(PHASES):
                if (job / "stop.request").exists():
                    raise InterruptedError("Stop requested at a stage boundary")
                if name in state["completed"] or phase not in ("all", name):
                    continue
                if idx and PHASES[idx - 1] not in state["completed"]:
                    raise ValueError("Missing verified previous stage")
                state.update(status="running", phase=name)
                atomic(file, state)
                try:
                    if name == "capture":
                        s = scene_dir(scene)
                        flags = [
                            "--scene-config",
                            s / "config.json",
                            "--scene-builder",
                            s / "build.py",
                            "--robot-selection",
                            ROOT / "robot.toml",
                            "--camera-config",
                            s / "cameras.json",
                            "--initial-joints",
                            s / "initial_joints.json",
                            "--capture-config",
                            ROOT / "stages/capture/config/capture.json",
                        ]
                        if (s / "demo.json").exists():
                            flags += ["--demo-config", s / "demo.json"]
                        run(
                            "simulation_human/functions/scene_service.py",
                            "start",
                            demo,
                            "--public",
                            pub,
                            *flags,
                        )
                        try:
                            stage(
                                "capture",
                                cap,
                                "--public",
                                pub,
                                prompt="Follow the robot_video_capture skill. Deliver complete synchronized scene observations, including available articulation motion; no target-task demonstrations. Stop after committed capture delivery.",
                            )
                            files = checked_recording(recording)
                        finally:
                            try:
                                run(
                                    "support/functions/capture_session.py",
                                    "release",
                                    "--run",
                                    cap,
                                    "--public",
                                    pub,
                                )
                            finally:
                                run(
                                    "simulation_human/functions/scene_service.py",
                                    "stop",
                                    demo,
                                )
                    elif name == "reconstruct":
                        from roboeden_runtime.agent_workspace import (
                            write_runtime_config,
                        )

                        rec.mkdir(parents=True, exist_ok=False)
                        data = tomllib.loads(
                            (
                                ROOT
                                / "stages/task_development/agent_generated/config.toml"
                            ).read_text()
                        )
                        data.pop("application")
                        data.pop("simulation")
                        binding = tomllib.loads(
                            (recording / "deployment/robot.toml").read_text()
                        )["robot"]
                        data["robot"]["selection"] = os.path.relpath(
                            (recording / "deployment" / binding["selection"]).resolve(
                                strict=True
                            ),
                            rec,
                        )
                        data["robot"]["camera_config"] = binding["camera_config"]
                        write_runtime_config(config, data, exclusive=True)
                        stage(
                            "reconstruction",
                            rec,
                            "--input",
                            recording,
                            prompt="Follow the rgbd_scene_assets skill using the mounted recording. Use the supplied agent_config.toml. Deliver a validated robot-base agent_bundle in the run directory and stop after reconstruction.",
                        )
                        files = [config, *checked_bundle(bundle)]
                        from roboeden_runtime.configuration import (
                            load_runtime_configuration,
                        )
                        from roboeden_runtime.hosting.scene import setup

                        setup(
                            bundle, load_runtime_configuration(config)
                        )  # Parse the actual delivered scene before admitting it.
                    elif name in ("tasks", "graph"):
                        target = proposal if name == "tasks" else design
                        if name == "graph":
                            graph_handoff(proposal, design, scene)
                        run(
                            "-m",
                            "support.task_design.run_roboeden_task_design",
                            "--input",
                            bundle,
                            "--agent-config",
                            config,
                            "--output",
                            target,
                            "--scene",
                            scene,
                            "--model-config",
                            model,
                            "--stage",
                            "imagine" if name == "tasks" else "all",
                            "--planning-mode",
                            "development",
                        )
                        if not read(target / "summary.json")["complete"]:
                            raise ValueError("Incomplete design")
                        if name == "tasks":
                            files = [
                                proposal / "imagination" / scene / f
                                for f in ("tasks.json", "response.json")
                            ]
                            files += [
                                proposal / "observations" / scene / "source.json",
                                proposal / "summary.json",
                            ]
                            if not read(files[0])["tasks"]:
                                raise ValueError("No initial tasks to develop")
                        else:
                            if read(
                                design / "imagination" / scene / "tasks.json"
                            ) != read(proposal / "imagination" / scene / "tasks.json"):
                                raise ValueError(
                                    "Graph catalog differs from the verified proposal"
                                )
                            folder = design / "joint_generation" / scene
                            (g,) = read(design / "state_graphs.json")
                            (sc,) = read(design / "tasks.json")
                            scope = read(folder / "prompt.json")["sequence_check"]
                            receipt_, draft, _ = project(
                                g,
                                read(folder / "response.json")["sequence_checks"][-1][
                                    "draft"
                                ],
                                scope,
                                sc,
                            )
                            atomic(design / "minimum.json", receipt_)
                            atomic(design / "development-draft.json", draft)
                            files = [
                                design / n
                                for n in (
                                    "minimum.json",
                                    "development-draft.json",
                                    "state_graphs.json",
                                )
                            ]
                    else:
                        from support.task_design.supervisor.store import init
                        from support.task_design.supervisor.graph import (
                            development_routes,
                        )
                        from support.task_design.supervisor.store import scene_data
                        from support.stage3.products import load, head

                        run(
                            "-m",
                            "support.task_design.start_campaign",
                            "init",
                            board,
                            "--scene",
                            scene,
                            "--design",
                            design,
                            "--bundle",
                            bundle,
                            "--agent-config",
                            config,
                            "--seats",
                            seats,
                        )
                        atomic(
                            board / "development-draft.json",
                            read(design / "development-draft.json"),
                        )
                        init(sup, board)
                        worker = subprocess.Popen(
                            [
                                sys.executable,
                                "-B",
                                "-m",
                                "support.task_design.supervisor",
                                "serve",
                                str(sup),
                                "--model-config",
                                str(model),
                                "--port",
                                "0",
                            ],
                            cwd=ROOT,
                            env=e,
                        )
                        routes, accepted = {}, set()
                        try:
                            while worker.poll() is None:
                                current = read(sup / "state.json")
                                accepted = set(current["scene"]["accepted"])
                                routes, _ = development_routes(
                                    scene_data(sup, current, scene)["graph"],
                                    current["scene"]["pinned"],
                                    accepted,
                                )
                                if (
                                    routes
                                    and set(routes) <= accepted
                                    and all(
                                        j["status"] == "accepted"
                                        and j.get("published_product")
                                        for j in current["jobs"].values()
                                    )
                                ):
                                    (sup / "pause.request").touch()
                                    break
                                if (job / "stop.request").exists():
                                    (sup / "pause.request").touch()
                                    raise InterruptedError(
                                        "Paused scheduling; inspect any live assigned leads before resuming"
                                    )
                                time.sleep(3)
                            worker.wait(timeout=30)
                            if (
                                worker.returncode
                                or not routes
                                or not set(routes) <= accepted
                            ):
                                raise ValueError(
                                    "Development stopped before acceptance"
                                )
                        finally:
                            (sup / "pause.request").touch()
                            if worker.poll() is None:
                                worker.wait(timeout=30)
                        version = head(sup)
                        load(sup, version)
                        export_product(
                            sup / "products" / version / "agent_generated",
                            job / "pack",
                            scene,
                            version,
                        )
                        files = [job / "pack/manifest.json"]
                    state["completed"][name] = receipt(files)
                    state.update(status="finished" if name == "develop" else "ready")
                    atomic(file, state)
                except BaseException as exc:
                    state.update(
                        status="paused"
                        if isinstance(exc, InterruptedError)
                        else "failed",
                        reason=str(exc),
                    )
                    atomic(file, state)
                    raise
    return job
