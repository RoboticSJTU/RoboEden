import json
import tomllib
import pytest
from roboeden.cli.core import (
    ROOT,
    SCENES,
    select_pack,
    validate,
    DEFAULT,
    settings,
    settings_file,
    atomic,
)
from roboeden.cli.graph import minimum, project
from roboeden.cli.learn import checked_recording, checked_bundle, verify, receipt
from roboeden.cli.studio import evidence
from roboeden.services.tests.test_supervisor import fixture
from roboeden.stages.skill_learning.supervisor.store import scene_data
from roboeden.stages.task_imagination.task_graph.routes import routes


def test_profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = validate(
        dict(DEFAULT, backend="api", api_base_url="http://127.0.0.1:5100/v1")
    )
    atomic(settings_file(), cfg)
    assert settings() == cfg
    with pytest.raises(ValueError):
        validate(dict(cfg, codex_base_url="https://untrusted.example/v1"))
    with pytest.raises(ValueError):
        validate(dict(cfg, api_base_url="https://user:pass@example.org/v1"))


def test_reconstruction_rebases_resources_and_keeps_recorded_robot(tmp_path):
    from roboeden.cli.learn import write_reconstruction_config

    recording = tmp_path / "capture/recording"
    deployment = recording / "deployment"
    deployment.mkdir(parents=True)
    (deployment / "robot_config.json").write_text("{}")
    (deployment / "robot.toml").write_text(
        'schema_version = 1\n[robot]\nselection = "robot_config.json"\ncamera_config = "capture.json"\n'
    )
    output = tmp_path / "reconstruction/agent_config.toml"
    output.parent.mkdir()
    write_reconstruction_config(recording, output)
    data = tomllib.loads(output.read_text())
    assert "application" not in data and "simulation" not in data
    assert (output.parent / data["robot"]["selection"]).resolve() == deployment / "robot_config.json"
    assert data["robot"]["camera_config"] == "capture.json"
    for group, key, expected in (
        ("robot", "package_config", "runtime/libraries/config.toml"),
        ("inference", "network_source", "runtime/third_party/GraspGenX"),
        ("inference", "network_checkpoints", "runtime/resources/models/graspgenx/release"),
    ):
        assert (output.parent / data[group][key]).resolve() == (ROOT / expected).resolve()


def test_official_packs():
    for k in SCENES:
        assert select_pack(k, "learned") != select_pack(k, "online")
        with pytest.raises(ValueError):
            select_pack(k, "online", ROOT / "runtime/packs" / k)


def test_tree():
    arcs = [
        dict(source=u, target=v)
        for u, v in [(0, 1), (1, 2), (1, 3), (0, 4), (4, 2), (0, 5), (5, 3)]
    ]
    tree, _ = minimum(range(6), arcs, 0, [2, 3])
    assert len(tree) == 3 and {e["source"] for e in tree} == {0, 1}
    with pytest.raises(ValueError):
        minimum(range(7), arcs, 0, [6])


def test_development_uses_compiled_witness(tmp_path):
    s = fixture(tmp_path)
    sid = s["scene"]["id"]
    source = scene_data(tmp_path, s, sid)
    scope = json.loads((tmp_path / "inputs" / sid / "scope.json").read_text())
    out, _, g = project(
        source["graph"], source["draft"], scope["inventory"], scope["scene"]
    )
    assert set(out["witnesses"]) == set(routes(g))
    assert out["after"] <= out["before"] and out["status"] == "optimal"


def test_incomplete_artifacts(tmp_path):
    atomic(tmp_path / "result.json", {"status": "failed"})
    with pytest.raises(ValueError):
        checked_recording(tmp_path)
    atomic(tmp_path / "bundle.json", {"schema": "foreign"})
    with pytest.raises(ValueError):
        checked_bundle(tmp_path)
    with pytest.raises(ValueError):
        evidence("../outside")


def test_full_handoff_checks(tmp_path, monkeypatch):
    import roboeden.cli.learn as flow

    monkeypatch.setattr(flow, "ROOT", tmp_path)
    c = tmp_path / "capture"
    r = tmp_path / "reconstruct"
    for p, v in {
        "result.json": {
            "status": "complete",
            "reconstruction_ready": True,
            "frames": 1,
        },
        "rgbd_manifest.json": {
            "frames": [{"rgb_paths": {"w": "a"}, "depth_paths": {"w": "b"}}]
        },
        "segments.json": {},
        "deployment/robot.toml": {},
        "a": {},
        "b": {},
        "scene_rgb.mp4": {},
    }.items():
        atomic(c / p, v)
    files = receipt(checked_recording(c))
    verify(files)
    for p in ["scene", "catalog", "params"]:
        atomic(r / p, {})
    atomic(
        r / "bundle.json",
        dict(
            schema="roboeden-agent-assets-v1",
            world_frame="robot_base",
            scene="scene",
            catalog="catalog",
            model_parameters="params",
        ),
    )
    verify(receipt(checked_bundle(r)))
    atomic(c / "result.json", {"status": "changed"})
    with pytest.raises(ValueError):
        verify(files)


def test_graph_handoff_preserves_proposal(tmp_path):
    from roboeden.cli.learn import graph_handoff

    old, new = tmp_path / "tasks", tmp_path / "graph"
    atomic(old / "summary.json", {"complete": True})
    atomic(old / "observations/ws001/source.json", {"digest": "fixture"})
    for name, data in [
        ("tasks", {"tasks": ["inspect"]}),
        ("response", {"result": ["inspect"]}),
    ]:
        atomic(old / f"imagination/ws001/{name}.json", data)
    atomic(old / "tasks.json", ["immutable"])
    graph_handoff(old, new, "ws001")
    assert not (new / "tasks.json").exists()
    assert (old / "imagination/ws001/response.json").read_bytes() == (
        new / "imagination/ws001/response.json"
    ).read_bytes()
    atomic(new / "imagination/ws001/tasks.json", {})
    assert json.loads((old / "imagination/ws001/tasks.json").read_bytes())["tasks"] == [
        "inspect"
    ]
    with pytest.raises(FileExistsError):
        graph_handoff(old, new, "ws001")


def test_isolated_provider_lease(monkeypatch):
    for name in (
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    import httpx
    from threading import Thread
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from roboeden.cli.relay import stage_environment

    records = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            records.append(
                (
                    self.path,
                    self.headers["Authorization"],
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"upstream result")

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        thread = Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = dict(
                DEFAULT,
                backend="api",
                api_base_url=f"http://127.0.0.1:{upstream.server_port}/custom",
                model="test-model",
                key_env="TEST_UPSTREAM_KEY",
            )
            with stage_environment(
                cfg, {"TEST_UPSTREAM_KEY": "upstream-fixture"}
            ) as child:
                assert "upstream-fixture" not in child.values()
                url = child["ROBOEDEN_PROVIDER_URL"] + "/responses"
                auth = {"Authorization": "Bearer " + child["EDEN_STAGE_LEASE"]}
                assert httpx.post(url, json={"model": "test-model"}).status_code == 403
                assert (
                    httpx.post(url, headers=auth, json={"model": "other"}).status_code
                    == 400
                )
                assert (
                    httpx.post(url, headers=auth, json={"model": "test-model"}).content
                    == b"upstream result"
                )
                assert records == [
                    (
                        "/custom/responses",
                        "Bearer upstream-fixture",
                        {"model": "test-model"},
                    )
                ]
        finally:
            upstream.shutdown()
            thread.join()


def test_view_planning_uses_shared_geometry():
    module = "src/roboeden_action_tools/view_planning.py"
    source = ROOT / "roboeden/stages/skill_learning/seed/action_tools" / module
    template = source.read_bytes()
    assert b"roboeden_pointcloud._visibility" in template
    for name in (*SCENES, "online-starter"):
        assert (ROOT / "runtime/packs" / name / "product/action_tools" / module).read_bytes() == template
