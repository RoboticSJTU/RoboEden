"""Two concurrent checkouts, independent publication, safe stops and real launch isolation."""

import json

import pytest

from roboeden.stages.skill_learning.practice import products
from roboeden.stages.skill_learning.practice.client import post, send
from roboeden.stages.task_imagination.infra.model_config import load_models
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.skill_learning.supervisor import limits
from roboeden.stages.skill_learning.supervisor.events import lane, receive
from roboeden.stages.skill_learning.supervisor.leads import dispatch
from roboeden.stages.skill_learning.supervisor.planning import schedule
from roboeden.stages.skill_learning.supervisor.watchdog import audit
from roboeden.services.tests.test_supervisor import fixture, model


def lanes(root):
    state = fixture(root)
    schedule(root, state, load_models(), model)
    dispatch(root, state, load_models())
    return state, [(job, lane(root, state, job)) for job in state["jobs"].values()]


def test_parallel_full_products(tmp_path):
    s, [(a, ra), (b, rb)] = lanes(tmp_path)
    base = products.head(tmp_path)

    def edit(run, name, txt):
        (run / "agent_generated" / name).write_text(txt)

    def publish(j, r):
        j["l5_product"] = products.revision(products.snapshot(r / "agent_generated"))
        return products.promote(tmp_path, j, r, j["l5_product"])

    skill = "library_mcp/src/action_skills/manipulation/grasp_with_vertical_lift.py"
    variant = "library_mcp/src/action_skills/manipulation/grasp_offset.py"
    planner = "task_planner/prompt.md"
    edit(ra, skill, "# compatible optimization\n")
    edit(rb, variant, "# separate public variant\n")
    edit(rb, planner, "Keep the task planner change.\n")
    first = publish(a, ra)
    assert (
        first != base
        and (rb / "agent_generated" / skill).read_text()
        != "# compatible optimization\n"
    )
    products.sync(tmp_path, b, rb)
    assert (rb / "agent_generated" / skill).read_text() == "# compatible optimization\n"
    edit(ra, "task_planner/experience.md", "Retain a concurrent change.\n")
    a["product_base"] = first
    publish(a, ra)
    final = publish(b, rb)
    new = products.load(tmp_path, final)
    assert new[skill][1] == b"# compatible optimization\n" and variant in new
    assert new[planner][1] == b"Keep the task planner change.\n"
    assert new["task_planner/experience.md"][1] == b"Retain a concurrent change.\n"
    assert products.load(tmp_path, base)[skill] != new[skill]


def test_overlap_requires_resolution_and_frozen_product(tmp_path):
    _, [(a, ra), (b, rb)] = lanes(tmp_path)
    key = "task_planner/prompt.md"
    for r, msg in ((ra, "first"), (rb, "second")):
        (r / "agent_generated" / key).write_text(msg)
    for j, r in ((a, ra), (b, rb)):
        j["l5_product"] = products.revision(products.snapshot(r / "agent_generated"))
    first = products.promote(tmp_path, a, ra, a["l5_product"])
    with pytest.raises(ValueError, match="Publication conflict"):
        products.promote(tmp_path, b, rb, b["l5_product"])
    with pytest.raises(ValueError, match="Resolve"):
        products.sync(tmp_path, b, rb)
    assert (rb / "product-conflicts" / first / "shared" / key).read_text() == "first"
    (rb / "agent_generated" / key).write_text("both")
    products.sync(tmp_path, b, rb, first)
    with pytest.raises(ValueError, match="frozen"):
        products.promote(tmp_path, b, rb, b["l5_product"])
    assert products.head(tmp_path) == first


@pytest.mark.parametrize("kind", ["space", "action", "task"])
def test_pause_not_requeued(tmp_path, kind):
    s, [(j, run), _] = lanes(tmp_path)
    (tmp_path / limits.CONFIG.name).write_text(
        f"[limits]\naction_tokens={10 if kind == 'action' else 100}\ntask_tokens={10 if kind == 'task' else 100}\n"
    )
    act = j["packet"]["sequence"][0]
    write_atomic(
        run / "trial.json",
        dict(
            observation="The opening is too narrow", token_usage=dict(planner_tokens=11)
        ),
    )
    if kind == "space":
        send(
            run, "task_paused", dict(reason="Opening too narrow", evidence="trial.json")
        )
    else:
        send(run, "action_started", dict(action=act))
        send(run, "action_attempt", dict(action=act, evidence="trial.json"))
    receive(tmp_path, s, load_models(), model)
    assert (
        j["status"] == "paused"
        and j["pause"]["reason"]
        and (run / "supervisor-inbox/pause-stop.json").exists()
    )
    assert (
        not s["scene"]["verified"]
        and read_json(tmp_path / "state.json")["jobs"] == s["jobs"]
    )
    schedule(tmp_path, s, load_models(), model)
    assert (
        sum(job["task"] == j["task"] for job in s["jobs"].values()) == 1
        and j["task"] not in s["order"]
    )
    assert not any(
        c.get("job") in {k for k, v in s["jobs"].items() if v == j}
        for c in audit(tmp_path)["checks"]
    )
    with pytest.raises(ValueError, match="paused"):
        send(run, "l5_started", {})


def test_limits_strict_and_same_named_action(tmp_path):
    cap = dict(action_tokens=10, task_tokens=100)
    costs = dict(
        total=100,
        edges=[
            dict(edge=json.dumps(["v1", "Pick"]), total=5),
            dict(edge=json.dumps(["v2", "Pick"]), total=5),
        ],
    )
    assert limits.over_budget(costs, cap) is None
    costs["edges"][0]["total"] = 6
    assert limits.over_budget(costs, cap)["tokens"] == 11


def test_checkpoint_and_protected_runtime_fail_closed(tmp_path):
    s, [(job, r), _] = lanes(tmp_path)
    bad = post(r, "action_started", dict(action=job["packet"]["sequence"][0]))
    receive(tmp_path, s, load_models(), model)
    assert job["acks"][bad]["status"] == "feedback_rejected" and not job.get(
        "working_on"
    )
    (r / "agent_generated" / products.PROTECTED[0]).write_text("invalid")
    with pytest.raises(ValueError, match="required product boundary"):
        products.sync(tmp_path, job, r)


@pytest.mark.parametrize("review_case", ["reference", "alternative", "repair", "interrupted"])
def test_real_replay_contract_from_mock_peer(tmp_path, review_case):
    from datetime import datetime, timezone

    s, [(job, run), _] = lanes(tmp_path)
    started = send(run, "l5_started", {})
    receive(tmp_path, s, load_models(), model)
    tested = read_json(run / "supervisor-inbox" / started)["product"]
    assert tested == job["l5_product"]
    planner = run / "planner-runs/l5-01"
    (planner / "initial").mkdir(parents=True)
    # Published image bytes stand in for simulated RGB observations in this contract test.
    (planner / "initial/camera.png").write_bytes(b"start")
    write_atomic(
        planner / "input.json",
        dict(
            instruction=job["packet"]["task"],
            step_index=0,
            observation_id="test:0",
            images={"eye": str(planner / "initial/camera.png")},
        ),
    )
    write_atomic(planner / "session.json", dict(thread_id="independent"))
    actions = []
    groups = []
    for index, action in enumerate(job["packet"]["sequence"]):
        aid = f"r{index}"
        path = run / "host/control/logs" / aid
        write_atomic(
            path / "result.json",
            dict(
                action_id=aid,
                action="test_skill",
                input_observation_id=f"test:{index}",
                final_observation_id=f"test:{index + 1}",
                status="completed",
                executions=["simulated"],
                action_steps=1,
                command_outcome_unknown=False,
                started_at=datetime.now(timezone.utc).isoformat(),
                final_images=[dict(camera_id="eye", file="final.png")],
            ),
        )
        (path / "final.png").write_bytes(b"successor")
        actions.append(
            dict(server="roboeden-skills", tool="test_skill", status="completed")
        )
        groups.append([aid])
    write_atomic(planner / "actions.json", actions)
    write_atomic(
        planner / "result.json",
        dict(
            status="completed",
            outcome_source="planner",
            execution_mode="whole_task_benchmark",
            action_count=len(actions),
            thread_id="independent",
        ),
    )
    send(run, "l5_finished", {})
    if review_case == "interrupted":
        result = read_json(planner / "result.json")
        write_atomic(
            planner / "result.json",
            dict(
                result,
                status="stopped",
                outcome_source="host",
                reason="Planner connection interrupted",
                action_outcome_unknown=True,
            ),
        )
        ticket = send(
            run, "l5_submit", dict(replay="planner-runs/l5-01", groups=groups)
        )
        receive(tmp_path, s, load_models(), model)
        issue = job["acks"][ticket]["rework"]
        assert issue["stage"] == "evidence" and "unknown motion" in issue["next"]
        assert job["status"] == "active" and not job.get("published_product")
        return
    bad = send(run, "l5_submit", dict(replay="planner-runs/l5-01", groups=[]))
    submission = send(
        run, "l5_submit", dict(replay="planner-runs/l5-01", groups=groups)
    )

    def reviewer(prompt, views, *args, **kw):
        assert len(views) == len(groups) + 1 and views[0].camera_name == "C0 / eye"
        if review_case == "repair":
            return dict(
                goal="fail",
                order="not_required",
                matches=[],
                rework=dict(
                    stage="action",
                    at_call=1,
                    reason="The object did not lift clear of the table.",
                    next="Inspect the gripper opening and the grasp receipt.",
                ),
            )
        matches = [
            {"reference": i + 1, "after_call": i + 1} for i in range(len(groups))
        ]
        return dict(
            goal="pass",
            order="not_required",
            matches=matches if review_case == "reference" else [],
            rework=None,
        )

    receive(tmp_path, s, load_models(), reviewer)
    assert job["acks"][bad]["status"] == "rework_required"
    assert job["acks"][bad]["rework"]["stage"] == "submission"
    if review_case == "repair":
        from roboeden.stages.skill_learning.practice.client import wait_ack

        ack = wait_ack(run, submission)
        assert ack == read_json(run / "supervisor-inbox/l5-review.json")
        issue = ack["rework"]
        assert (
            issue == job["rework"]
            and issue["stage"] == "action"
            and issue["at_call"] == 1
        )
        assert issue["review_id"] == submission and issue["receipt"] == groups[0][0]
        assert job["status"] == "active" and not job.get("published_product")
        assert not s["scene"]["verified"]
        repeated = send(
            run, "l5_submit", dict(replay="planner-runs/l5-01", groups=groups)
        )
        receive(tmp_path, s, load_models(), reviewer)
        assert wait_ack(run, repeated)["rework"] == issue
        action = job["packet"]["sequence"][0]
        send(run, "action_started", dict(action=action))
        receive(tmp_path, s, load_models(), reviewer)
        assert job["working_on"] == action and "rework" not in job
        assert job["status"] == "active" and len(s["jobs"]) == 2
    else:
        assert job["status"] == "accepted" and job["published_product"] == tested
        assert (
            bool(job["published_references"])
            == bool(s["scene"]["verified"])
            == (review_case == "reference")
        )


def test_guard_stops_only_after_safe_boundary(tmp_path):
    import subprocess
    import sys
    import time

    from roboeden.stages.skill_learning.practice import guard

    (tmp_path / "supervisor-inbox").mkdir()
    proc = subprocess.Popen(
        [
            sys.executable,
            guard.__file__,
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
        ],
        cwd=tmp_path,
    )
    try:
        (tmp_path / "supervisor-inbox/task-paused.json").write_text("{}")
        time.sleep(0.1)
        assert proc.poll() is None
        (tmp_path / "supervisor-inbox/pause-stop.json").write_text("{}")
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)


def test_only_finite_clients_get_a_controller(tmp_path):
    from roboeden.services.functions.manage_mcps import configuration
    assert "roboeden-skills" in configuration("task_development", run=tmp_path)
    (tmp_path / "SUPERVISED-LEAD.md").touch()
    assert "roboeden-skills" not in configuration("task_development", run=tmp_path)


def test_old_snapshot_does_not_pause_long_or_interrupted_actions(tmp_path, monkeypatch):
    from roboeden.stages.skill_learning.supervisor import telemetry

    (tmp_path / limits.CONFIG.name).write_text(
        "[limits]\naction_seconds=1\naction_tokens=100\ntask_tokens=1000\n"
    )
    policy = limits.settings(tmp_path)
    assert policy == {"action_tokens": 100, "task_tokens": 1000}
    monkeypatch.setattr(telemetry, "usage", lambda *a: dict(total=10, edges=[]))
    job = dict(task="t", status="active", activity=[dict(kind="action_started", time=1, reference="Lift")])
    assert limits.check(tmp_path, {}, job, tmp_path, policy) is None
