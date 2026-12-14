"""Real user-service crash recovery on a closed synthetic board, with no GPU or model."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import pytest

from roboeden.services.tests.test_supervisor import fixture
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.skill_learning.supervisor import managed_service, worker_owner
from roboeden.stages.skill_learning.campaign.start import process_identity


def test_proxy_file_is_private_and_scoped(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    f = managed_service.proxy_file("test-unit", {"HTTPS_PROXY": "http://example.invalid", "no_proxy": ""})
    assert f.read_text() == 'HTTPS_PROXY="http://example.invalid"\nno_proxy=""\n'
    assert f.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="multiline"):
        managed_service.proxy_file("test-unit", {"HTTPS_PROXY": "a\nb"})
    assert f.read_text().startswith("HTTPS_PROXY=")


def test_managed_guardian_adopts_worker_after_sigkill(tmp_path, monkeypatch):
    if not shutil.which("systemd-run") or subprocess.run(
        ["systemctl", "--user", "show-environment"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode:
        pytest.skip("Needs a Linux user service manager")
    state = fixture(tmp_path)
    state["scene"]["accepted"] = ["open", "store", "lift"]
    write_atomic(tmp_path / "state.json", state)
    image = tmp_path / "board/observations/desk/agentview.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")
    unit, _ = managed_service.command(tmp_path, None, "127.0.0.1", 0, 60)
    # Synthetic, launcher-only routes; no change to the user service manager.
    monkeypatch.setenv("https_proxy", "http://ws-test.invalid:12345")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,ws-test.invalid")

    def assert_routing(pid):
        env = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
        assert b"https_proxy=http://ws-test.invalid:12345" in env
        assert b"NO_PROXY=localhost,127.0.0.1,ws-test.invalid" in env

    def pid():
        return int(subprocess.check_output(
            ["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"], text=True))

    try:
        assert managed_service.start(tmp_path, None, "127.0.0.1", 0, 60).startswith("http://127.0.0.1:")
        first = pid()
        worker = worker_owner.owner(tmp_path)
        assert first > 1 and worker
        assert_routing(first)
        assert_routing(read_json(tmp_path / "worker.json")["pid"])
        os.kill(first, signal.SIGKILL)
        deadline = time.monotonic() + 18
        while time.monotonic() < deadline:
            second = pid()
            if (second > 1 and second != first and worker_owner.owner(tmp_path) == worker
                    and read_json(tmp_path / "worker.json")["epoch"] > time.time() - 3):
                break
            time.sleep(.25)
        else:
            pytest.fail("No confirmed guardian restart")
        time.sleep(3.1)
        assert pid() == second and worker_owner.owner(tmp_path) == worker
        assert_routing(second)
        assert not read_json(tmp_path / "state.json")["jobs"]
    finally:
        write_atomic(tmp_path / "pause.request", {"reason": "Synthetic test ended"})
        for _ in range(100):
            if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode:
                break
            time.sleep(.1)
        if (tmp_path / "dashboard.json").exists():
            d = read_json(tmp_path / "dashboard.json")
            if process_identity(d["pid"]) == d["ticks"]:
                os.kill(d["pid"], signal.SIGTERM)
        runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        (runtime / "roboeden-supervisor" / (unit + ".env")).unlink(missing_ok=True)
