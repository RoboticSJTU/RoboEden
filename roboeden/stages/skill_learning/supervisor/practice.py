"""Run a single supervised practice session and return its verified product revision."""

import subprocess
import sys
import time

from roboeden.stages.skill_learning.edge_io import read_json
from roboeden.stages.skill_learning.practice.products import head, load
from roboeden.stages.task_imagination.task_graph.routes import development_routes

from .store import init, scene_data


def practice(*, repository, environment, board, sup, job, scene, model):
    init(sup, board)
    worker = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "roboeden.stages.skill_learning.supervisor",
            "serve",
            str(sup),
            "--model-config",
            str(model),
            "--port",
            "0",
        ],
        cwd=repository,
        env=environment,
    )
    routes, accepted = {}, set()
    try:
        while worker.poll() is None:
            current = read_json(sup / "state.json")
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
    return version
