"""Verify method boundaries without starting a model, simulator or robot."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from roboeden.cli.core import PHASES, ROOT, SCENES, scene_dir
from roboeden.stages.skill_learning.campaign.assignment import FEEDBACK_FILES
from roboeden.stages.skill_learning.supervisor import practice as session
from roboeden.stages.task_imagination.infra.model_config import load_models
from roboeden.stages.task_imagination.scheduling.batch_selection import pareto_frontier
from roboeden.services.functions.manage_mcps import stage_manifest


def test_public_scene_registry():
    for scene in SCENES:
        folder = scene_dir(scene)
        assert folder.resolve() == ROOT / "roboeden/simulation/scenes" / scene
        for file in ("build.py", "config.json", "cameras.json", "initial_joints.json"):
            assert (folder / file).is_file()
        assert len((folder / "test_tasks.txt").read_text().splitlines()) == 5
    with pytest.raises(ValueError):
        scene_dir("../assets")


def test_stage_profiles_and_run_names():
    assert PHASES == ("capture", "reconstruct", "tasks", "graph", "develop")
    assert load_models()["supervisor"]
    for stage in ("capture", "reconstruction", "task_development"):
        for supervised in ([False, True] if stage == "task_development" else [False]):
            path = stage_manifest(ROOT, stage, supervised)
            profile = tomllib.loads(path.read_text())
            assert profile["name"] == stage
            assert profile["write"] == []
            reads = [(ROOT / entry).resolve() for entry in profile["read"]]
            assert any((ROOT / profile["skill"]).is_relative_to(r) for r in reads)
            for entry in reads:
                for private in ("roboeden/simulation", "runtime/packs", "roboeden/evaluation", "roboeden/stages/deployment"):
                    target = ROOT / private
                    assert not entry.is_relative_to(target)
                    assert not target.is_relative_to(entry)


def test_capture_uses_shared_robot_selection():
    capture = stage_manifest(ROOT, "capture", False)
    config = json.loads((capture.parent / "config/capture.json").read_text())
    pointer = ROOT / config["robot_selection"]
    assert pointer == ROOT / "runtime/robot.toml"
    assert config["robot_selection"] in tomllib.loads(capture.read_text())["read"]
    profile = tomllib.loads(pointer.read_text())["robot_config"]
    assert (pointer.parent / profile).is_file()


def test_isolated_feedback_entrypoint(tmp_path):
    for name in FEEDBACK_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    subprocess.run(
        [sys.executable, "-E", "-S", "-m", "roboeden.stages.skill_learning.edge_io", "--help"],
        cwd=tmp_path, check=True, capture_output=True,
    )


def test_batch_tradeoffs_and_dominance():
    rows = [
        dict(tasks=[name], gain=gain, cost=cost, overlap=overlap)
        for name, gain, cost, overlap in [
            ("reuse", 4, 3, 0.5), ("simple", 2, 1, 0.5),
            ("distinct", 2, 3, 0), ("dominated", 1, 3, 0.5),
        ]
    ]
    assert [row["tasks"][0] for row in pareto_frontier(rows)] == [
        "reuse", "simple", "distinct",
    ]


def test_practice_rejects_early_shutdown(tmp_path, monkeypatch):
    class Worker:
        returncode = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            return self.returncode

    monkeypatch.setattr(session, "init", lambda *_: None)
    monkeypatch.setattr(session.subprocess, "Popen", lambda *args, **kw: Worker())
    with pytest.raises(ValueError, match="before acceptance"):
        session.practice(
            repository=ROOT, environment={}, board=tmp_path, sup=tmp_path,
            job=tmp_path, scene="ws001", model=Path("model.toml"),
        )
    assert (tmp_path / "pause.request").is_file()
