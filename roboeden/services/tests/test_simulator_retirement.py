import json
from types import SimpleNamespace

import pytest

from roboeden.stages.skill_learning.edge_io import digest, write_atomic
from roboeden.stages.skill_learning.execution.stage_phase import (
    pending_restore,
    check_restore_args,
    verify_generation,
)
from roboeden.stages.skill_learning.supervisor.simulator_retirement import freeze


def scenario(tmp, monkeypatch):
    from roboeden.stages.skill_learning.supervisor import recovery
    from roboeden.stages.skill_learning.supervisor import simulator_retirement as retire

    monkeypatch.setattr(recovery, "relay_alive", lambda j: False)
    monkeypatch.setattr(recovery, "session_processes", lambda r, t: [])
    monkeypatch.setattr(retire, "phase_gone", lambda *a: True)
    root, run = tmp / "supervisor", tmp / "lane"
    logs = run / "host/control/logs"
    a, b = "1" * 32, "2" * 32
    lease = "3" * 32
    t = dict(lane="stand", phase="place", lease=lease)
    write_atomic(root / "gpu/status.json", dict(active=[t], blocked=["stand"]))
    write_atomic(
        root / "gpu/phases" / (lease + ".json"),
        dict(ticket=t, status="interrupted", before=[a]),
    )
    rec = logs / a / "result.json"
    write_atomic(
        rec,
        dict(
            status="completed",
            command_outcome_unknown=False,
            action_id=a,
            executions=["trial"],
            final_observation_id="old:10",
        ),
    )
    (logs / b).mkdir()
    (logs / b / "events.jsonl").write_text('{"phase":"planning"}\n')
    cp = run / "host/checkpoints" / ("after-" + a)
    write_atomic(
        cp / "checkpoint.json", dict(observation_id="old:10", state_id="snapshot")
    )
    (cp / "physics.bin").write_bytes(b"sim")
    write_atomic(cp / "manifest.json", {p.name: digest(p) for p in cp.iterdir()})
    owner = dict(pid=20, start_ticks="impossible-tick")
    write_atomic(
        run / "host/host.json",
        dict(
            backend="simulation",
            owner=owner,
            control_output=str(logs.parent),
            log_directory=str(logs),
        ),
    )
    write_atomic(
        run / "session.json",
        dict(control_output=str(logs.parent), log_directory=str(logs), owner=owner),
    )
    (logs.parent / ".controller.lock").touch()
    (run / "session.lock").touch()
    (run / "dispatch").mkdir()
    (run / "dispatch/stage_phase.py").touch()
    j = dict(
        start_ticks="1",
        task="stand",
        status="active",
        working_on="place",
        activity=[
            dict(
                kind="action_completed",
                receipt=dict(file=str(rec.relative_to(run)), sha256=digest(rec)),
            )
        ],
    )
    return root, run, t, dict(jobs=dict(j=j)), cp, logs / b


@pytest.mark.parametrize("block", ["live", "real", "paused", "damaged", "second", "l5"])
def test_refuse_ambiguous_or_live(tmp_path, monkeypatch, block):
    root, run, t, s, cp, orphan = scenario(tmp_path, monkeypatch)
    if block == "live":
        from roboeden.stages.skill_learning.supervisor import recovery

        monkeypatch.setattr(recovery, "session_processes", lambda *a: [2])
    if block == "real":
        p = run / "host/host.json"
        write_atomic(p, dict(json.loads(p.read_text()), backend="hardware"))
    if block == "paused":
        (root / "pause.request").touch()
    if block == "damaged":
        (cp / "physics.bin").write_bytes(b"changed")
    if block == "second":
        (orphan.parent / ("4" * 32)).mkdir()
    if block == "l5":
        s["jobs"]["j"]["working_on"] = {"phase": "l5"}
    with pytest.raises(ValueError):
        freeze(root, s, "j", run, t)
    assert (run / "session.json").is_file() and orphan.is_dir()


def test_retire_then_verify_new_generation(tmp_path, monkeypatch):
    root, run, t, s, cp, orphan = scenario(tmp_path, monkeypatch)
    proof = freeze(root, s, "j", run, t)
    assert proof == freeze(root, s, "j", run, t)
    assert (
        proof["verdict"] is None and proof["unresolved_action"] not in proof["receipts"]
    )
    hist = run / "retired-simulators" / t["lease"]
    assert (hist / orphan.name / "events.jsonl").is_file() and not (
        hist / orphan.name / "result.json"
    ).exists()
    plan = pending_restore(run)
    with pytest.raises(ValueError):
        check_restore_args(run, plan, SimpleNamespace(phase="command"))
    out = run / plan["output"]
    check_restore_args(
        run, plan, SimpleNamespace(phase="start", output=out, resume_checkpoint=cp)
    )
    write_atomic(
        out / "host.json",
        dict(
            backend="simulation",
            owner=dict(pid=2, start_ticks="new"),
            checkpoint_restore=dict(
                restored_from_state_id="snapshot", observation_id="new:10"
            ),
        ),
    )
    with pytest.raises(RuntimeError):
        verify_generation(run, plan, "wrong:10")
    assert pending_restore(run)
    verify_generation(run, plan, "new:10")
    assert not pending_restore(run)
