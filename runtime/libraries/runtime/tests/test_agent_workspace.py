import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from roboeden_runtime.agent_workspace import (
    bound_settings, copy_workspace, validate_binding, write_runtime_config,
)
from roboeden_runtime.hosting.planner import planner_command
from roboeden_runtime.hosting.session import write_private
from roboeden_runtime.process import identity


@pytest.fixture
def product(tmp_path):
    source = tmp_path / "source" / "agent_generated"
    planner = source / "task_planner"
    planner.mkdir(parents=True)
    (planner / "run.py").write_text(
        "import action_skills\n"
        "from pathlib import Path\n"
        "print(Path(__file__).resolve().parent)\n"
        "print(action_skills.VERSION)\n"
    )
    for filename in ("config.toml", "prompt.md", "experience.md"):
        (planner / filename).write_text("baseline")
    src = source / "library_mcp/src"
    src.mkdir(parents=True)
    (src / "action_skills.py").write_text("VERSION = 'stage3'\n")
    (src / "roboeden_action_tools.py").touch()
    (source / "config.toml").write_text(
        'schema_version = 1\n'
        '[robot]\nselection = "../../runtime/resources/robot.toml"\ncamera_config = "old.json"\n'
        'package_config = "../../runtime/resources/packages.toml"\n'
        '[inference]\nnetwork_source = "../../runtime/resources/inference"\n'
        'network_checkpoints = "../../runtime/resources/models"\n'
        '[observation]\ndepth_margin_m = 0.1\n'
        '[simulation]\nscene_package = "../../runtime/resources/reconstruction"\n'
        '[application]\nmodule = "action_skills"\nworking_directory = "library_mcp"\n'
        'source_roots = ["library_mcp/src"]\n'
    )
    return source


def test_snapshot_rebases_paths_without_overwriting_edits(tmp_path, product):
    output = tmp_path / "runs/stage/deep/id"
    output.mkdir(parents=True)
    copied = copy_workspace(product, output / "agent_generated")
    config = tomllib.loads((copied / "config.toml").read_text())
    assert (copied / config["robot"]["selection"]).resolve() == tmp_path / "runtime/resources/robot.toml"
    assert (copied / config["inference"]["network_source"]).resolve() == tmp_path / "runtime/resources/inference"
    assert (copied / config["simulation"]["scene_package"]).resolve() == tmp_path / "runtime/resources/reconstruction"
    assert config["robot"]["camera_config"] == "old.json"
    local_prompt = copied / "task_planner/prompt.md"
    local_prompt.write_text("campaign edit")
    with pytest.raises(FileExistsError):
        copy_workspace(product, copied)
    assert local_prompt.read_text() == "campaign edit"
    assert (product / "task_planner/prompt.md").read_text() == "baseline"


def test_snapshot_rejects_links_that_could_reuse_external_code(tmp_path, product):
    (product / "leak").symlink_to(product.parent)
    destination = tmp_path / "agent_generated"
    with pytest.raises(ValueError, match="symlinks"):
        copy_workspace(product, destination)
    assert not destination.exists()


def test_deployment_cannot_select_application(tmp_path, product):
    deployment = tmp_path / "deployment.toml"
    deployment.write_text(
        'schema_version = 1\n[robot]\nrobot_configs = "robots"\nrobot_id = "new"\n'
        '[application]\nmodule = "other"\nsource_roots = ["outside"]\n'
    )
    output = tmp_path / "runtime.toml"
    config = bound_settings(product, output, deployment)
    assert config["robot"] == {
        "robot_configs": "robots", "robot_id": "new", "package_config": "runtime/resources/packages.toml",
    }
    assert config["observation"]["depth_margin_m"] == 0.1
    assert config["application"]["module"] == "action_skills"
    write_runtime_config(output, config)
    assert validate_binding(output, product)[0] == [product / "library_mcp/src"]
    config["application"]["source_roots"] = ["."]
    write_runtime_config(output, config)
    with pytest.raises(ValueError, match="inside the selected"):
        validate_binding(output, product)


def test_planner_uses_evaluation_snapshot_not_modified_source(tmp_path, product):
    run = tmp_path / "evaluation"
    (run / "public").mkdir(parents=True)
    (run / "host").mkdir()
    snapshot = copy_workspace(product, run / "agent_generated")
    runtime = run / "public/runtime.toml"
    write_runtime_config(runtime, bound_settings(snapshot, runtime))
    session = run / "session.json"
    write_private(session, dict(schema_version=1, owner=identity(), agent_config=str(runtime)))
    info = run / "host/host.json"
    info.write_text(json.dumps(dict(status="ready", session_file=str(session))))
    (product / "library_mcp/src/action_skills.py").write_text("VERSION = 'changed'\n")
    with pytest.raises(ValueError, match="same run"):
        planner_command(product, info, [])
    command, environment = planner_command(snapshot, info, [])
    result = subprocess.run(command, env=environment, check=True, capture_output=True, text=True)
    assert result.stdout.splitlines() == [str(snapshot / "task_planner"), "stage3"]
    host = json.loads(info.read_text())
    for control, entry in [
        ({}, "evaluation_planner"),
        ({"online_skill_repair": 1}, "repair_planner"),
    ]:
        control.update(output=str(run / "task"), stop_file=str(run / "STOP"))
        info.write_text(json.dumps({**host, "task_control": control}))
        command, _ = planner_command(snapshot, info, ["--instruction", "Sort."])
        assert command.count("--whole-task-benchmark") == 1
        assert command[command.index("-m") + 1] == "roboeden_runtime.hosting." + entry


def test_planner_rejects_missing_local_skill_package(tmp_path, product):
    run = tmp_path / "evaluation"
    (run / "host").mkdir(parents=True)
    snapshot = copy_workspace(product, run / "agent_generated")
    config = snapshot / "config.toml"
    write_private(run / "session.json", dict(schema_version=1, owner=identity(), agent_config=str(config)))
    info = run / "host/host.json"
    info.write_text(json.dumps(dict(status="ready", session_file=str(run / "session.json"))))
    (snapshot / "library_mcp/src/roboeden_action_tools.py").unlink()
    with pytest.raises(ValueError, match="roboeden_action_tools must come from"):
        planner_command(snapshot, info, [])


def test_planner_cli_forwards_operator_contract_and_records_run(tmp_path, monkeypatch):
    from roboeden_runtime.hosting import planner

    recorded = []
    workspace = tmp_path / "agent_generated"
    info = tmp_path / "host.json"
    output = tmp_path / "task"
    monkeypatch.setattr(
        sys, "argv", ["planner", "--agent-generated", str(workspace), "--host-info", str(info),
                     "--operator-contract", "current_operator.json", "--output", str(output)],
    )

    def command(workspace, host_info, arguments):
        recorded.append((workspace, host_info, arguments))
        return [sys.executable], {}

    def trace(command, run, codex_home, role, environment):
        assert command == [sys.executable]
        assert (run, codex_home, role) == (tmp_path, output / "codex-home", "planner")
        assert environment["ROBOEDEN_TRACED_PLANNER"] == str(output)
        return 0

    monkeypatch.setattr(planner, "planner_command", command)
    monkeypatch.setattr(planner, "run_recorded", trace)
    with pytest.raises(SystemExit) as result:
        planner.main()
    assert result.value.code == 0
    assert recorded == [(workspace, info,
                         ["--output", str(output), "--operator-contract", "current_operator.json"])]
