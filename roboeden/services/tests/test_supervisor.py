"""Cold reservation, named telemetry, patch scope, acceptance boundary and health tests."""

from copy import deepcopy
from itertools import combinations
import json
import time

import pytest

from roboeden.services.mcps.local_sequence import server
from roboeden.stages.skill_learning.practice import products
from roboeden.stages.skill_learning.supervisor.action_names import locate, reference, splice
from roboeden.stages.task_imagination.task_graph.routes import rebuild
from roboeden.stages.skill_learning.supervisor.events import receive, lane
from roboeden.stages.skill_learning.supervisor.contract import packet_ok
from roboeden.stages.skill_learning.supervisor.leads import dispatch
from roboeden.stages.skill_learning.supervisor.planning import schedule
from roboeden.stages.skill_learning.supervisor.projection import working_edges
from roboeden.stages.skill_learning.supervisor.simulation import propose, finish
from roboeden.stages.skill_learning.supervisor.store import scene_data, version
from roboeden.stages.skill_learning.supervisor.service import heartbeat
from roboeden.stages.skill_learning.supervisor.watchdog import audit
from roboeden.stages.skill_learning.supervisor.telemetry import usage
from roboeden.stages.skill_learning.practice.client import send
from roboeden.stages.task_imagination.infra.model_config import load_models
from roboeden.stages.skill_learning.edge_io import write_atomic, read_json


def fixture(root, *, nested=False):
    sid = "desk"
    names = ["open", "store", "lift"]

    def step(name, obj, pre, eff):
        return dict(instruction=name, object_ids=[obj], precondition=pre, effect=eff)

    grab = step("Pull open.", "drawer", "(and)", "(and (open drawer))")
    lift = step("Lift cup.", "cup", "(and)", "(and (held cup))")
    # The non-nested fixture still shares operators/families, but the composite
    # operates on an additional physical object and is not exact route coverage.
    store_steps = [grab, lift] if nested else [
        dict(grab, object_ids=["drawer", "shelf"]), dict(lift, object_ids=["cup", "shelf"])
    ]
    sc = dict(
        inventory=dict(scene_id=sid, task_names=names, reference_ids=["drawer", "cup", "shelf"]),
        scene=dict(
            scene_id=sid,
            tasks=[dict(name=n, instruction=n) for n in names],
            entities=[dict(name=n, joints=[]) for n in ["drawer", "cup", "shelf"]],
        ),
    )
    draft = dict(
        predicates=["(open ?x)", "(held ?x)"],
        initial_state="(and)",
        equivalent_task_groups=[],
        tasks=[
            dict(
                task_name=n,
                required_initial_facts="(and)",
                feasible=True,
                paths=[dict(atomic_steps=steps)],
            )
            for n, steps in zip(names, [[grab], store_steps, [lift]])
        ],
    )
    graph = rebuild(draft, sc)
    ver = version(root, sid, draft, graph)
    write_atomic(root / "inputs" / sid / "scope.json", sc)
    s = dict(
        id="test",
        simulation=True,
        journal=[],
        jobs={},
        order=[],
        ranking_input=None,
        scene=dict(
            id=sid,
            seats=2,
            version=ver,
            verified={},
            accepted=[],
            pinned={},
            board="board",
        ),
    )
    write_atomic(root / "state.json", s)
    return s


def model(prompt, *args, **kwargs):
    b = json.loads(prompt["user"])
    if "unstarted" in b:
        return {"tasks": {name: {"apply": [i for i, opt in b["options"].items() if opt["task"] == name],
                                  "reason": "Use matching fixture changes only."} for name in b["unstarted"]}}
    if "options" in b:
        return dict(option_id=b["options"][0]["option_id"], reason="Best fixture trade-off.")
    if "local_sequence" in prompt:
        patch = dict(
            steps=[
                {
                    **b["selected_path"]["atomic_steps"][0],
                    "instruction": b["change"]["replacement"][0],
                }
            ],
            required_initial_facts=b["required_initial_facts"],
            add_predicates=[],
        )
        return server.materialize(
            prompt["local_sequence"],
            server.check(prompt["local_sequence"], patch),
            [{"ok": True, "patch": patch}],
        )
    return dict(order=sorted(v["id"] for v in b["candidates"]),
                families={s["id"]: "articulation/handle" if "drawer" in s["objects"] else "lift/lift_cup"
                          for s in b["steps"] if "family" not in s})


def test_published_edge_releases_claim_only_for_matching_scene_and_skill(tmp_path):
    state = fixture(tmp_path)
    models = load_models()
    schedule(tmp_path, state, models, model)
    owner = next(job for job in state["jobs"].values() if job["task"] == "open")
    owner["status"] = "active"
    next(job for job in state["jobs"].values() if job["task"] == "lift")["status"] = "paused"

    path = "library_mcp/src/action_skills/open_fixture.py"
    skill = {path: (0, b"# Tested skill implementation\n")}
    version = products.archive(tmp_path, {**products.snapshot(products.SEED), **skill})
    pointer = tmp_path / "shared-product.json"
    entry = dict(
        operator=owner["operators"][0],
        step_key=owner["capability_steps"][0],
        files=[path],
        model_revision=None,
        skill_version=products.revision(skill),
    )

    for publication in (
        {"version": version},
        {"version": version, "edges": {"trial": {**entry, "model_revision": "old"}}},
        {"version": version, "edges": {"trial": {**entry, "skill_version": "old"}}},
    ):
        write_atomic(pointer, publication)
        schedule(tmp_path, state, models, model)
        assert all(job["task"] != "store" for job in state["jobs"].values())

    write_atomic(pointer, {"version": version, "edges": {"trial": entry}})
    schedule(tmp_path, state, models, model)
    assert any(
        job["task"] == "store" and job["status"] == "reserved"
        for job in state["jobs"].values()
    )
    assert owner["status"] == "active"


def test_merged_reservations_and_exact_name_events(tmp_path):
    s = fixture(tmp_path)
    m = load_models()
    schedule(tmp_path, s, m, model)
    dispatch(tmp_path, s, m)
    jobs = list(s["jobs"].items())
    assert {j["task"] for _, j in jobs} == {"lift", "open"}
    assert all(
        set(a["operators"]).isdisjoint(b["operators"])
        for (_, a), (_, b) in combinations(jobs, 2)
    )
    jid, j = next((k, j) for k, j in jobs if j["task"] == "open")
    run = lane(tmp_path, s, j)
    assert set(read_json(run / "assignment.json")) == {"task", "sequence"}
    assert not list(run.glob("*pddl*")) and not (run / "edge-plan.json").exists()
    send(run, "action_started", dict(action="Pull open."))
    receive(tmp_path, s, m, model)

    def marked():
        return working_edges(scene_data(tmp_path, s, "desk")["graph"], s["jobs"])

    assert marked()[0]["action"] == "Pull open."
    initial = deepcopy(scene_data(tmp_path, s, "desk")["draft"])
    propose(tmp_path, s, jid, 0, 1, ["Pull the drawer open."])
    receive(tmp_path, s, m, model)
    revised = scene_data(tmp_path, s, "desk")["draft"]
    assert revised["tasks"][1:] == initial["tasks"][1:]
    assert marked()[0]["action"] == "Pull the drawer open."
    send(run, "action_started", dict(action="Pull open."))
    receive(tmp_path, s, m, model)
    assert (
        s["journal"][-1]["event"] == "feedback_rejected"
        and marked()[0]["action"] == "Pull the drawer open."
    )
    finish(tmp_path, s, jid)
    write_atomic(
        tmp_path / "verified-replays" / jid / "a-fake.json", {"verdict": "pass"}
    )
    receive(tmp_path, s, m, model)
    assert j["status"] == "accepted" and not marked()
    assert any(e["event"] == "acceptance_rejected" for e in s["journal"])
    assert usage(tmp_path, s, j)["total"] == 18
    schedule(tmp_path, s, m, model)
    assert len(s["jobs"]) == 2 and s["scene"]["verified"]
    # Store still needs the cup lift being developed by the other seat.
    assert s["journal"][-1]["decisions"][0]["conflicts"] == ["lift/lift_cup"]
    before = deepcopy(s)
    receive(tmp_path, s, m, model)
    assert s == before
    with pytest.raises(ValueError):
        packet_ok(dict(task="Open.", sequence=["(and (open drawer))"]))


def test_splice_and_duplicate_names():
    seq = ["Lift.", "Place.", "Lift."]
    with pytest.raises(ValueError):
        locate(seq, "Lift.")
    second = {"name": "Lift.", "occurrence": 2}
    assert reference(seq, 2) == second and locate(seq, second) == 2
    change = dict(
        operation="insert",
        before=[],
        after=["Turn."],
        anchor={"before": second},
        working_on="Turn.",
    )
    assert splice(seq, change) == (2, 0, ["Lift.", "Place.", "Turn.", "Lift."])
    assert (
        splice(
            seq,
            dict(operation="delete", before=[second], after=[], working_on="Place."),
        )[2]
        == seq[:2]
    )
    with pytest.raises(ValueError):
        splice(seq, {**change, "working_on": "Missing."})
    with pytest.raises(ValueError):
        splice(
            seq, dict(operation="delete", before=["Place."], after=[], working_on=None)
        )


def test_watchdog_checks_itself_and_delegates(tmp_path):
    s = fixture(tmp_path)
    m = load_models()
    schedule(tmp_path, s, m, model)
    dispatch(tmp_path, s, m)
    jid, j = next(iter(s["jobs"].items()))
    run = lane(tmp_path, s, j)
    write_atomic(
        run / "agent_trace/summary.json",
        dict(
            agents={
                "child": dict(
                    role="planner", turns={"turn": dict(start_epoch=0, end_epoch=1)}
                )
            }
        ),
    )
    heartbeat(tmp_path, "idle", 60)
    assert audit(tmp_path)["checks"][0]["status"] == "running"
    late = audit(tmp_path, now=time.time() + 610)
    assert jid in late["investigations"] and late["checks"][0]["status"] == "overdue"
    assert any(c["agent"] == "child" for c in late["checks"])
    assert (run / "supervisor-inbox/development-review.json").exists()


def test_policy_inherits_actual_sequence_override(tmp_path):
    policy = tmp_path / "model.toml"
    policy.write_text(
        '[defaults]\nmodel="one"\nreasoning_effort="low"\n[roles.joint_generation]\nmodel="another"\nreasoning_effort="high"\n'
    )
    assert (
        load_models(policy)["local_sequence"] == load_models(policy)["joint_generation"]
    )
    assert load_models()["supervisor"] == {
        "model": "codex:gpt-6.2-astra",
        "reasoning_effort": "high",
    }


def test_one_scene_only_and_named_insert_delete(tmp_path):
    from roboeden.stages.skill_learning.supervisor.store import init

    with pytest.raises(ValueError, match="exactly one"):
        init(tmp_path / "other", [tmp_path / "b1", tmp_path / "b2"])
    s = fixture(tmp_path)
    with pytest.raises(ValueError, match="Different scene"):
        scene_data(tmp_path, s, "other")
    old = scene_data(tmp_path, s, "desk")["draft"]
    scope = read_json(tmp_path / "inputs/desk/scope.json")
    scope.update(
        draft=old,
        change=dict(
            task="open", path_index=0, start=0, count=0, replacement=["Align cup."]
        ),
    )
    patch = dict(
        steps=[
            dict(
                instruction="Align cup.",
                object_ids=["cup"],
                precondition="(and)",
                effect="(and (aligned cup))",
            )
        ],
        required_initial_facts="(and)",
        add_predicates=["(aligned ?x)"],
    )
    inserted, graph = server.apply(scope, patch)
    assert inserted["tasks"][1:] == old["tasks"][1:] and len(graph["edges"]) == 5
    scope.update(
        draft=inserted,
        change=dict(task="open", path_index=0, start=0, count=1, replacement=[]),
    )
    removed, graph = server.apply(scope, {**patch, "steps": [], "add_predicates": []})
    assert removed["tasks"] == old["tasks"] and len(graph["edges"]) == 4


def test_watchdog_model_review_is_once_per_audit(tmp_path):
    from roboeden.stages.skill_learning.supervisor.watchdog import investigate

    s = fixture(tmp_path)
    m = load_models()
    schedule(tmp_path, s, m, model)
    dispatch(tmp_path, s, m)
    heartbeat(tmp_path, "idle", 60)
    late = audit(tmp_path, now=time.time() + 605)
    calls = []

    def reviewer(prompt, *a, **kw):
        calls.append(prompt)
        return dict(
            checks={
                k: "Inspect the last control receipt and identify the pending dependency."
                for k in json.loads(prompt["user"])
            }
        )

    investigate(tmp_path, s, m, reviewer)
    investigate(tmp_path, s, m, reviewer)
    assert len(calls) == 1 and all(
        (
            lane(tmp_path, s, s["jobs"][k]) / "supervisor-inbox/supervisor-review.json"
        ).exists()
        for k in late["investigations"]
    )
    assert not s["scene"]["verified"]


def test_guardian_restarts_dead_worker_without_dispatching(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    from roboeden.stages.skill_learning.supervisor.store import ROOT

    s = fixture(tmp_path)
    s["scene"]["accepted"] = [
        "open",
        "store",
        "lift",
    ]  # Closed synthetic board: no model or physical work.
    write_atomic(tmp_path / "state.json", s)
    image = tmp_path / "board/observations/desk/agentview.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"mock")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "roboeden.stages.skill_learning.supervisor",
            "serve",
            str(tmp_path),
            "--port",
            "0",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    def wait_for(test):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if proc.poll() is not None:
                pytest.fail(proc.stderr.read().decode())
            if value := test():
                return value
            time.sleep(0.05)
        pytest.fail("No guardian transition")

    try:
        f = tmp_path / "worker.json"
        first = wait_for(lambda: read_json(f)["pid"] if f.exists() else None)
        os.kill(first, signal.SIGKILL)
        wait_for(
            lambda: (
                f.exists()
                and read_json(f)["pid"] != first
                and read_json(f)["phase"] == "idle"
            )
        )
        assert read_json(tmp_path / "state.json")["jobs"] == {}
    finally:
        (tmp_path / "pause.request").touch()
        proc.wait(timeout=8)
        from urllib.request import urlopen
        from roboeden.stages.skill_learning.supervisor.dashboard_server import ensure
        web = read_json(tmp_path / "dashboard.json")
        try:
            assert ensure(tmp_path, "127.0.0.1", 0) == web["port"]
            with urlopen(f"http://127.0.0.1:{web['port']}/campaign-status.json", timeout=2) as response:
                assert json.load(response)["paused"]
        finally:
            os.kill(web["pid"], signal.SIGTERM)


def test_l5_selected_route_live_status_and_development_counts(tmp_path):
    from roboeden.stages.skill_learning.supervisor.monitor import publish

    state = fixture(tmp_path)
    # Prefer the two-step route; the single-step tasks share its unknown operators.
    state["scene"]["seats"] = 1

    def choose_store(prompt, *args, **kwargs):
        options = json.loads(prompt["user"]).get("options")
        if options is None:
            return model(prompt, *args, **kwargs)
        option = next(row for row in options if row["tasks"] == ["store"])
        return {"option_id": option["option_id"], "reason": "Prioritize downstream reuse."}

    schedule(tmp_path, state, load_models(), choose_store)
    dispatch(tmp_path, state, load_models())
    jid, job = next(iter(state["jobs"].items()))
    assert job["task"] == "store"
    run = lane(tmp_path, state, job)
    for name in job["packet"]["sequence"]:
        send(
            run,
            "action_started",
            dict(action=name, category="manipulate", action_skills=["a", "a", "b"]),
        )
        write_atomic(run / "trial.json", dict(token_usage=dict(planner_tokens=7)))
        send(run, "action_attempt", dict(action=name, evidence="trial.json"))
    send(run, "l5_started", {})
    receive(tmp_path, state, load_models(), model)
    image = tmp_path / "board/observations/desk/agentview.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")

    def view():
        publish(tmp_path, state)
        data = read_json(tmp_path / "public/live.json")
        return data["scene"], data["jobs"][0]["usage"]

    sc, u = view()
    assert [e["action"] for e in sc["working_edges"]] == job["packet"]["sequence"]
    assert all(e["scope"] == "l5" and e["job"] == jid for e in sc["working_edges"])
    assert sc["task_status"] == dict(store="active", open="queued", lift="queued")
    assert u["curves"]["started"][-1] == {"x": 2, "y": 14}
    assert u["curves"]["completed"] == [{"x": 0, "y": 14}]
    rows = [e for e in u["edges"] if e["category"]]
    assert len(rows) == 2 and all(
        e["completed_edges_at_start"] == 0 and e["total"] == 7 for e in rows
    )
    assert not state["scene"]["verified"]
    send(run, "l5_finished", {})
    receive(tmp_path, state, load_models(), model)
    assert not view()[0]["working_edges"] and job["status"] == "active"
    send(run, "l5_started", {})
    send(run, "action_started", dict(action="Lift cup."))
    receive(tmp_path, state, load_models(), model)
    assert [e["scope"] for e in view()[0]["working_edges"]] == ["action"]
    finish(tmp_path, state, jid)
    receive(tmp_path, state, load_models(), model)
    sc, u = view()
    assert sc["task_status"]["store"] == "accepted" and not sc["working_edges"]
    assert u["curves"]["completed"][-1] == {"x": 2, "y": u["total"]}


def test_drain_requires_acceptance_and_publication_without_backfill(tmp_path, monkeypatch):
    from roboeden.stages.skill_learning.supervisor import service

    s = dict(jobs={"bowl":dict(task="nest",status="accepted",published_product="p1"),
                   "cups":dict(task="group",status="active",l5_ended=True)})
    write_atomic(tmp_path/"drain.json",{"jobs":{"bowl":"nest","cups":"group"}})
    monkeypatch.setattr(service,"receive",lambda *args:None)
    monkeypatch.setattr(service,"publish",lambda *args:None)
    monkeypatch.setattr(service,"dispatch",lambda *args:pytest.fail("draining cannot backfill"))
    monkeypatch.setattr(service,"schedule",lambda *args:pytest.fail("draining cannot reserve seats"))
    for change, paused in [({},False),({"status":"accepted"},False),({"published_product":"p2"},True)]:
        s["jobs"]["cups"].update(change)
        write_atomic(tmp_path/"state.json",s)
        service.cycle(tmp_path,{})
        assert (tmp_path/"pause.request").exists() is paused


def test_peer_reviews_previously_covered_and_preserves_live_job(tmp_path):
    state = fixture(tmp_path, nested=True)
    models = load_models()
    schedule(tmp_path, state, models, model)
    jid, job = next(iter(state["jobs"].items()))
    assert job["task"] == "store" and "open" in state["scene"]["covered_sequences"]
    dispatch(tmp_path, state, models)
    propose(tmp_path, state, jid, 0, 1, ["Pull the drawer open by the knob."])
    receive(tmp_path, state, models, model)
    active = deepcopy(job)
    schedule(tmp_path, state, models, model)
    review = next(e for e in state["journal"] if e["event"] == "peer_sequences_reviewed")
    assert set(review["decisions"]) == {"open", "lift"}
    assert [e["task"] for e in review["applied"]] == ["open"]
    assert state["jobs"] == {jid: active} and state["scene"]["accepted"] == []
    draft = scene_data(tmp_path, state, "desk")["draft"]
    assert draft["tasks"][0]["paths"][0]["atomic_steps"][0]["instruction"] == job["packet"]["sequence"][0]
    schedule(tmp_path, state, models, model)
    assert sum(e["event"] == "peer_sequences_reviewed" for e in state["journal"]) == 1


def test_peer_rejects_cross_task_and_overlap():
    from roboeden.stages.skill_learning.supervisor.peer_revision import selections
    opts = {"1": dict(task="a", start=0, count=2), "2": dict(task="a", start=1, count=1)}
    brief = {"unstarted": {"a": {}, "b": {}}}
    for a, b in [(["1", "2"], []), ([], ["1"])]:
        with pytest.raises(ValueError):
            selections({"tasks": {"a": dict(apply=a, reason="test"), "b": dict(apply=b, reason="test")}},
                       brief, opts)
