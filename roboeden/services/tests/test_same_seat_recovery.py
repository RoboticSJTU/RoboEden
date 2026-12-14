"""Fault injection for dependency pinning, watchdog handoff, leases and exact-seat recovery."""

import json
import time
import os
from pathlib import Path
import subprocess
import sys

import pytest

from roboeden.stages.skill_learning.practice.runtime_pin import freeze, mount_source
from roboeden.stages.skill_learning.practice.replay import assess
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.skill_learning.execution import gpu_lease
from roboeden.stages.skill_learning.supervisor import recovery, relay, stall_watch


def test_pinned_libraries_survive_host_edits_and_reject_tampering(tmp_path):
    source = tmp_path / "libraries"
    source.mkdir()
    (source / "config.toml").write_text("old")
    (source / "alias").symlink_to("config.toml")
    base = tmp_path / "runs/task_design"
    base.mkdir(parents=True)
    a = base / "A"
    a.mkdir()
    b = base / "B"
    b.mkdir()
    lane = Path("seat-one")
    write_atomic(a / "state.json", {"jobs": {"one": {"lane": lane.name}}})
    old = freeze(a, source)
    (source / "config.toml").write_text("new")
    tree = mount_source(tmp_path, lane, old)
    assert (tree / "alias").read_text() == "old" and (
        freeze(b, source) / "libraries/alias"
    ).read_text() == "new"
    check = subprocess.run(
        [
            "bwrap",
            "--bind",
            "/",
            "/",
            "--ro-bind",
            str(tree),
            str(source),
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; assert Path({str(source / 'alias')!r}).read_text()=='old'",
        ],
        capture_output=True,
    )
    assert check.returncode == 0, check.stderr
    assert freeze(a, source) == old
    (tree / "config.toml").write_text("forged")
    with pytest.raises(ValueError, match="snapshot changed"):
        mount_source(tmp_path, lane, old)


def test_l5_interruption_owned_by_host_before_lead_submission(tmp_path):
    import hashlib

    gpu = tmp_path / "gpu"
    run = tmp_path / "lead"
    run.mkdir()
    ticket = {"lane": "cups", "phase": "l5", "lease": "test"}
    write_atomic(gpu / "lanes" / hashlib.sha256(b"cups").hexdigest(), {"run": str(run)})
    receipt = gpu_lease.registered_replay(gpu, ticket, "planner-runs/l5-01")
    assert read_json(receipt[0])["status"] == "running"
    gpu_lease.close_replay(receipt, False, "signal=SIGTERM")
    assert not (receipt[1] / "result.json").exists()
    job = {"l5_ended": False, "l5_product": "frozen", "l5_epoch": 0, "task": "cups"}
    issue = assess(
        tmp_path,
        {"jobs": {"j": job}},
        "j",
        run,
        {"replay": "planner-runs/l5-01"},
        None,
        None,
    )
    assert (
        issue["stage"] == "host"
        and issue["lease"] == "test"
        and not (tmp_path / "verified-replays").exists()
    )


def test_wait_phase_identifies_sender_not_a_timeout():
    # A fresh Linux process has no unrelated native threads sharing signal disposition.
    probe = """
import os, signal, subprocess, sys
from roboeden.stages.skill_learning.execution.gpu_lease import wait_phase
watched = {signal.SIGUSR1}
signal.pthread_sigmask(signal.SIG_BLOCK, watched)
p = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(9)'])
try:
    os.kill(os.getpid(), signal.SIGUSR1)
    try: wait_phase(p, 4, watched)
    except InterruptedError as e: assert f'signal=SIGUSR1 sender_pid={os.getpid()}' in str(e)
    else: raise AssertionError('missing interruption')
finally:
    p.terminate();p.wait()
"""
    subprocess.run([sys.executable, "-c", probe], check=True, timeout=10)


def test_relay_claim_wins_once_even_for_overlapping_startup(tmp_path):
    out = tmp_path / "executed"
    folder = tmp_path / "claim"
    relay.plan(
        folder,
        [sys.executable, "-c", f"open({str(out)!r},'a').write('started\\n')"],
        tmp_path / "relay.log",
    )
    children = [relay.spawn(folder, Path.cwd(), os.environ.copy()) for _ in range(2)]
    assert [p.wait(timeout=10) for p in children] == [0, 0]
    assert out.read_text() == "started\n" and read_json(folder / "owner.json")[
        "pid"
    ] in [p.pid for p in children]


@pytest.mark.parametrize(
    "phase",
    ["startup", "L1", "L2", "L3", "L4", {"phase": "l5"}, "submission", "publication"],
)
def test_watchdog_notifies_supervisor_and_only_supervisor_resumes(
    tmp_path, monkeypatch, phase
):
    from roboeden.stages.skill_learning.supervisor import limits, events

    run = tmp_path / "lane"
    run.mkdir()
    job = dict(
        task="cups",
        lane="same",
        status="active",
        pid=9876543,
        start_ticks="17",
        start_epoch=10,
        working_on=phase,
    )
    state = dict(simulation=False, jobs={"one": job}, scene={})
    write_atomic(
        tmp_path / "gpu/status.json", {"active": [], "queued": [], "blocked": []}
    )
    write_atomic(tmp_path / "recovery-policy.json", {"stall_seconds": 300})
    monkeypatch.setattr(events, "lane", lambda *a: run)
    monkeypatch.setattr(recovery, "lane", lambda *a: run)
    monkeypatch.setattr(limits, "check", lambda *a: None)
    called = []
    monkeypatch.setattr(recovery, "quiet", lambda *a: True)
    monkeypatch.setattr(
        recovery,
        "launch",
        lambda root, s, j, r, m, marker: called.append((j, r, marker)),
    )
    stall_watch.inspect(tmp_path, state, 309)
    early = read_json(tmp_path / "recovery-alerts.json")["alerts"]["one"]
    assert early["reason"] == "relay_exited" and early["eligible_at"] == 310
    recovery.recover_stalled(tmp_path, state, {}, now=309)
    assert not called
    stall_watch.inspect(tmp_path, state, 311)
    assert (
        read_json(tmp_path / "recovery-alerts.json")["alerts"]["one"]["phase"] == phase
    )
    assert not called
    recovery.recover_stalled(tmp_path, state, {}, now=311)
    assert [(j, r) for j, r, _ in called] == [("one", run)]
    called.clear()
    write_atomic(tmp_path / "gpu/status.json", {"active": [{"lane": "cups"}]})
    recovery.recover_stalled(tmp_path, state, {}, now=350)
    assert not called
    (tmp_path / "pause.request").touch()
    write_atomic(tmp_path / "gpu/status.json", {})
    recovery.recover_stalled(tmp_path, state, {}, now=400)
    assert not called


def test_reconcile_releases_only_proven_blocked_lane(tmp_path):
    from types import SimpleNamespace

    scheduler = gpu_lease.Scheduler(tmp_path, 2)
    a = dict(lane="a", lease="one", phase="l5")
    b = dict(lane="b", lease="two", phase="motion")
    scheduler.active = {"a": a, "b": b}
    scheduler.blocked = {"a"}
    broker = SimpleNamespace(scheduler=scheduler)
    write_atomic(
        tmp_path / "reconciled/one.json",
        dict(ticket=b, receipts=["unrelated"], verdict=None),
    )
    gpu_lease.Broker.service_actions(broker)
    assert scheduler.active == {"a": a, "b": b}
    write_atomic(
        tmp_path / "reconciled/one.json",
        dict(ticket=a, receipts=["terminal"], verdict=None),
    )
    gpu_lease.Broker.service_actions(broker)
    assert scheduler.active == {"b": b} and not scheduler.blocked


@pytest.mark.parametrize("orphan_worker", [False, True])
@pytest.mark.parametrize("mismatch", [None, "outstanding", "unknown", "extra"])
def test_interrupted_l5_reconciliation_from_original_records(
    tmp_path, monkeypatch, mismatch, orphan_worker
):
    """No submission from the lost Lead is required; all calls and all issued receipts must agree."""
    from roboeden.stages.skill_learning.supervisor.idle_reconciliation import interrupted_replay
    from roboeden.stages.skill_learning.execution import offline_idle
    from datetime import datetime, timezone

    from roboeden.stages.skill_learning.supervisor import replay_inference
    parked = []
    monkeypatch.setattr(offline_idle, "phase_gone", lambda *a: not orphan_worker or bool(parked))
    monkeypatch.setattr(replay_inference, "park", lambda *a: parked.append(a[-1]))
    run = tmp_path / "lane"
    logs = run / "host/control/logs"
    control = run / "host-2/control"
    for p in (logs.parent, control):
        p.mkdir(parents=True, exist_ok=True)
        (p / ".controller.lock").touch()
    write_atomic(
        run / "session.json",
        {"log_directory": str(logs), "control_output": str(control)},
    )
    now = time.time()
    stamp = datetime.now(timezone.utc).isoformat()
    ticket = {"lane": "cups", "lease": "one", "phase": "independent-l5"}
    entry = tmp_path / "gpu/replays/one.json"
    write_atomic(
        entry,
        dict(
            ticket=ticket,
            replay="planner-runs/02",
            started_at=now - 8,
            status="interrupted",
        ),
    )
    (tmp_path / "gpu/events.jsonl").write_text(
        json.dumps(dict(ticket, event="started", time=now - 8)) + "\n"
    )
    f = run / "planner-runs/02"
    write_atomic(
        f / "input.json",
        dict(instruction="Gather cups", step_index=0, observation_id="x:0"),
    )
    call = dict(
        id="toolcall",
        type="mcpToolCall",
        server="roboeden-skills",
        tool="lift",
        status="completed",
    )
    write_atomic(f / "actions.json", [call])
    events = (
        ["item/started"]
        if mismatch == "outstanding"
        else ["item/started", "item/completed"]
    )
    (f / "events.jsonl").write_text(
        "".join(
            json.dumps({"method": e, "params": {"item": call}}) + "\n" for e in events
        )
    )
    rec = dict(
        action_id="a",
        started_at=stamp,
        finished_at=stamp,
        status="completed",
        action="lift",
        input_observation_id="x:0",
        final_observation_id="x:1",
        executions=["one"],
        action_steps=1,
        command_outcome_unknown=mismatch == "unknown",
    )
    write_atomic(logs / "a/result.json", rec)
    if mismatch == "extra":
        write_atomic(logs / "b/result.json", dict(rec, action_id="b"))
    state = {
        "jobs": {
            "j": dict(
                task="cups",
                packet={"task": "Gather cups"},
                events={},
                start_ticks="1",
                l5_epoch=now - 10,
            )
        }
    }
    if mismatch:
        with pytest.raises(ValueError):
            interrupted_replay(tmp_path, state, "j", run, ticket)
        assert not parked
    else:
        proof = interrupted_replay(tmp_path, state, "j", run, ticket)
        assert parked == ([proof["final_observation"]] if orphan_worker else [])
        assert (
            proof["receipts"] == ["a"]
            and proof["verdict"] is None
            and not (f / "result.json").exists()
        )


def test_live_stall_drains_before_guard_exit_and_same_assignment_resume(
    tmp_path, monkeypatch
):
    from roboeden.stages.skill_learning.supervisor import limits

    run = tmp_path / "lane"
    run.mkdir()
    jid = "j"
    job = dict(
        task="t",
        lane="same",
        status="active",
        pid=123,
        start_ticks="17",
        start_epoch=10,
        working_on="L2",
    )
    state = dict(simulation=False, jobs={jid: job}, scene={})
    write_atomic(
        tmp_path / "gpu/status.json", {"active": [], "queued": [], "blocked": []}
    )
    write_atomic(tmp_path / "recovery-policy.json", {"stall_seconds": 300})
    write_atomic(
        tmp_path / "recovery-alerts.json",
        {"alerts": {jid: {"reason": "no_recent_work", "relay_ticks": "17"}}},
    )
    monkeypatch.setattr(recovery, "lane", lambda *a: run)
    monkeypatch.setattr(limits, "check", lambda *a: None)
    monkeypatch.setattr(recovery, "relay_alive", lambda j: True)
    calls = []
    monkeypatch.setattr(recovery, "launch", lambda *a: calls.append(a))
    recovery.recover_stalled(tmp_path, state, {}, now=311)
    assert (
        not calls
        and list((tmp_path / "gpu/restarting").iterdir())
        and not (run / "supervisor-inbox/recovery-stop.json").exists()
    )
    recovery.recover_stalled(tmp_path, state, {}, now=312)
    assert (run / "supervisor-inbox/recovery-stop.json").is_file() and not calls
    monkeypatch.setattr(recovery, "relay_alive", lambda j: False)
    monkeypatch.setattr(recovery, "quiet", lambda *a: True)
    recovery.recover_stalled(tmp_path, state, {}, now=313)
    assert len(calls) == 1 and calls[0][2:4] == (jid, run)
    assert (
        not list((tmp_path / "gpu/restarting").iterdir())
        and not (run / "supervisor-inbox/recovery-stop.json").exists()
    )


def test_real_lease_sigterm_persists_host_record(tmp_path):
    """Run the real lease client and broker with a no-motion stand-in for a killed planner."""
    import hashlib
    import threading

    lane = tmp_path / "seat"
    lane.mkdir()
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    write_atomic(
        gpu / "lanes" / hashlib.sha256(b"cups").hexdigest(), {"run": str(lane)}
    )
    code = Path(gpu_lease.__file__).resolve()
    with gpu_lease.Broker(("127.0.0.1", 0), gpu_lease.Request) as broker:
        broker.tokens = {"cups": "x" * 32}
        broker.maximum = 60
        broker.scheduler = gpu_lease.Scheduler(gpu, 1)
        th = threading.Thread(target=broker.serve_forever, daemon=True)
        th.start()
        write_atomic(
            lane / "gpu_lease.json",
            dict(
                lane="cups",
                host="127.0.0.1",
                port=broker.server_address[1],
                token="x" * 32,
            ),
        )
        args = [
            sys.executable,
            str(code),
            "run",
            "--phase",
            "l5",
            "--seconds",
            "40",
            "--",
            sys.executable,
            "-c",
            "from pathlib import Path; import time; Path('started').touch();time.sleep(30)",
            "--whole-task-benchmark",
            "--planner-result",
            "planner-runs/new/result.json",
        ]
        proc = subprocess.Popen(
            args, cwd=lane, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 5
            while not (lane / "started").exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert (lane / "started").is_file()
            proc.terminate()
            assert proc.wait(timeout=8) == 1
            deadline = time.monotonic() + 4
            while not broker.scheduler.blocked and time.monotonic() < deadline:
                time.sleep(0.03)
            assert broker.scheduler.blocked == {"cups"}
            (only,) = (gpu / "replays").glob("*.json")
            report = read_json(only)
            assert (
                report["status"] == "interrupted"
                and not report["terminal_file_present"]
            )
            assert f"signal=SIGTERM sender_pid={os.getpid()}" in report["reason"]
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            broker.shutdown()
            th.join(timeout=3)


def test_broker_restart_quarantines_only_unresolved_tickets(tmp_path):
    from uuid import uuid4
    import socket

    scheduler = gpu_lease.Scheduler(tmp_path, 2)
    ticket = dict(lane="cups", phase="l5", lease=uuid4().hex)
    entry = tmp_path / "replays" / (ticket["lease"] + ".json")
    write_atomic(
        entry, dict(ticket=ticket, status="running", replay="planner-runs/old")
    )
    gpu_lease.quarantine_orphans(scheduler, {"active": [ticket]})
    assert scheduler.blocked == {"cups"} and not scheduler.poisoned
    assert read_json(entry)["status"] == "interrupted"
    a, b = socket.socketpair()
    with a, b:
        peer = scheduler.reserve(dict(lane="bus", phase="motion"), a)
        assert peer["lane"] == "bus" and scheduler.active["cups"] == ticket


def test_resume_uses_revised_assignment_and_pending_deliveries(tmp_path):
    run = tmp_path / "seat"
    for name in (
        "supervisor-outbox/sub.json",
        "supervisor-outbox/acked.json",
        "planner-runs/1/result.json",
        "host/checkpoints/held/checkpoint.json",
    ):
        write_atomic(run / name, {})
    write_atomic(tmp_path / "verified-replays/one/pass.json", {})
    packet = {"task": "Gather cups", "sequence": ["Clear space", "Place upright"]}
    job = dict(
        packet=packet,
        working_on="Place upright",
        l5_ended=True,
        l5_product="tested",
        events={"acked.json": "hash"},
        activity=[{"kind": "action_completed", "reference": "Clear space"}],
    )
    ck = recovery.continuation(tmp_path, job, "one", run)
    assert ck["assignment"] == packet and ck["completed_actions"] == ["Clear space"]
    assert ck["pending_events"] == ["sub.json"] and ck["pending_reviews"] == [
        "pass.json"
    ]
    assert ck["checkpoints"] == ["host/checkpoints/held/checkpoint.json"]
    assert ck["planner_results"] == ["planner-runs/1/result.json"]


def test_publish_recovery_after_pointer_swap_and_peer_publish(tmp_path):
    from roboeden.services.tests.test_supervised_stage3 import lanes
    from roboeden.stages.skill_learning.practice import products

    _, [(a, ra), (b, rb)] = lanes(tmp_path)
    for j, run, filename in ((a, ra, "one"), (b, rb, "two")):
        (run / "agent_generated" / filename).write_text(filename)
        j["l5_product"] = products.revision(products.snapshot(run / "agent_generated"))
    first = products.promote(tmp_path, a, ra, a["l5_product"], review_id="original")
    latest = products.promote(tmp_path, b, rb, b["l5_product"], review_id="peer")
    assert first != latest
    assert (
        products.promote(tmp_path, a, ra, a["l5_product"], review_id="original")
        == first
    )
    assert products.head(tmp_path) == latest


def test_quota_wait_retries_same_seat_without_fake_progress(tmp_path, monkeypatch):
    from roboeden.stages.skill_learning.supervisor import limits
    from roboeden.stages.skill_learning.supervisor.provider_wait import quota_failure

    run = tmp_path / "original"
    run.mkdir()
    log = tmp_path / "launches/original.jsonl"
    log.parent.mkdir()
    failure = json.dumps(
        {"type": "turn.failed", "error": {"message": "You've hit your usage limit."}}
    )
    log.write_text(failure + '\n{"type":"turn.started"}\n')
    assert quota_failure(log) is None
    log.write_text(failure + "\n")
    job = dict(
        task="t",
        lane="original",
        status="active",
        start_ticks="7",
        pid=9,
        start_epoch=1,
    )
    state = dict(simulation=False, scene={}, jobs={"j": job}, journal=[])
    job["recovery_progress"] = recovery.progress_key(
        run, job
    )  # Last launch did no work.
    write_atomic(tmp_path / "recovery-policy.json", {"stall_seconds": 300})
    write_atomic(tmp_path / "gpu/status.json", {})
    write_atomic(
        tmp_path / "recovery-alerts.json",
        {"alerts": {"j": {"reason": "relay_exited", "relay_ticks": "7"}}},
    )
    monkeypatch.setattr(recovery, "lane", lambda *a: run)
    monkeypatch.setattr(limits, "check", lambda *a: None)
    monkeypatch.setattr(recovery, "relay_alive", lambda j: False)
    monkeypatch.setattr(recovery, "quiet", lambda *a: True)
    calls = []
    monkeypatch.setattr(recovery, "launch", lambda *a: calls.append(a))
    recovery.recover_stalled(tmp_path, state, {}, now=300)
    recovery.recover_stalled(tmp_path, state, {}, now=599)
    assert job["provider_wait"]["retry_at"] == 600 and job["status"] == "active"
    assert [e["event"] for e in state["journal"]] == [
        "waiting_provider_quota"
    ] and not calls
    write_atomic(tmp_path / "gpu/status.json", {"active": [{"lane": "t"}]})
    recovery.recover_stalled(tmp_path, state, {}, now=600)
    assert not calls
    write_atomic(tmp_path / "gpu/status.json", {})
    recovery.recover_stalled(tmp_path, state, {}, now=601)
    assert len(calls) == 1 and calls[0][2:4] == ("j", run)


def test_confirm_observed_effect_after_crash_without_repeating_motion(tmp_path):
    from roboeden.stages.skill_learning.practice.client import send
    from roboeden.stages.skill_learning.supervisor import events
    from roboeden.services.tests.test_supervised_stage3 import lanes

    state, [(job, run), _] = lanes(tmp_path)
    action = job["packet"]["sequence"][0]

    def submit(kind, **data):
        ident = send(run, kind, data)
        events.receive(tmp_path, state, {})
        return job["acks"][ident]

    submit("action_started", action=action)
    receipt = "host/control/logs/pink/result.json"
    proof = "trials/pink/frame.png"
    write_atomic(
        run / receipt,
        dict(
            action_id="pink",
            status="completed",
            action="place",
            executions=["one"],
            command_outcome_unknown=True,
            final_observation_id="obs:2",
        ),
    )
    write_atomic(run / "trials/pink/reply.json", {})
    (run / proof).write_bytes(b"observed outcome")
    job.update(start_ticks="123")
    assert (
        submit(
            "recovery_requested", reason="Interrupted after placement", evidence=proof
        )["status"]
        == "recovery_requested"
    )
    ck = recovery.continuation(tmp_path, job, "j", run)
    assert ck["unreported_action_evidence"]["controller_receipts"] == [receipt]
    assert ck["unreported_action_evidence"]["trial_replies"] == [
        "trials/pink/reply.json"
    ]
    assert not ck["completed_actions"]
    job["resume_incident"] = "123"
    assert submit("recovery_ready", incident="older")["error"]
    assert submit("recovery_ready", incident="123")["status"] == "same_seat_resumed"
    assert submit("action_completed", action=action, receipt=receipt, evidence=proof)[
        "error"
    ]
    assert job["working_on"] == action and len(job["activity"]) == 1
    record = read_json(run / receipt)
    write_atomic(run / receipt, dict(record, command_outcome_unknown=False))
    assert (
        submit("action_completed", action=action, receipt=receipt, evidence=proof)[
            "status"
        ]
        == "action_completed"
    )
    assert submit("action_completed", action=action, receipt=receipt, evidence=proof)[
        "error"
    ]
    assert [e["kind"] for e in job["activity"]] == [
        "action_started",
        "action_attempt",
        "action_completed",
    ]
    assert not job["working_on"] and not state["scene"]["accepted"]


def test_lead_can_request_immediate_guarded_restart(tmp_path, monkeypatch):
    from hashlib import sha256
    from roboeden.stages.skill_learning.supervisor import limits

    run = tmp_path / "lane"
    run.mkdir()
    job = dict(
        task="cups",
        status="active",
        start_ticks="4",
        start_epoch=1,
        pid=9,
        restart_request={"ticks": "4", "evidence": {"sha256": "new"}},
    )
    state = dict(simulation=False, scene={}, jobs={"j": job}, journal=[])
    write_atomic(tmp_path / "recovery-policy.json", {"stall_seconds": 300})
    gpu = tmp_path / "gpu/status.json"
    write_atomic(gpu, {"active": [{"lane": "cups"}]})
    monkeypatch.setattr(recovery, "lane", lambda *a: run)
    monkeypatch.setattr(limits, "check", lambda *a: None)
    monkeypatch.setattr(recovery, "relay_alive", lambda *a: True)
    gate = tmp_path / "gpu/restarting" / sha256(b"cups").hexdigest()
    job["recovery_progress"] = recovery.progress_key(run, job)
    recovery.recover_stalled(tmp_path, state, {}, now=10)
    assert not gate.exists()
    write_atomic(gpu, {})
    recovery.recover_stalled(tmp_path, state, {}, now=12)
    assert read_json(gate)["job"] == "j"
    recovery.recover_stalled(tmp_path, state, {}, now=13)
    assert read_json(run / "supervisor-inbox/recovery-stop.json")["incident"] == "4"


def test_resumed_relay_usage_counts_once_and_only_for_its_task(tmp_path):
    from roboeden.services.tests.test_supervised_stage3 import lanes
    from roboeden.stages.skill_learning.supervisor.telemetry import usage

    state, [(a, _), (b, _)] = lanes(tmp_path)
    jid = next(k for k, j in state["jobs"].items() if j is a)
    log = tmp_path / "recovery" / jid / "incident/resume.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(
        '{"type":"turn.completed","usage":{"input_tokens":8,"output_tokens":2}}\n'
    )
    assert usage(tmp_path, state, a)["total"] == 10
    assert not usage(tmp_path, state, b)["total"]
