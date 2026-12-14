"""Exercise the real supervisor and local model with a simulated Stage 3, never a robot."""

import argparse
from itertools import combinations
from pathlib import Path
from time import time
from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.task_imagination.infra.model_config import CONFIG, load_models
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from .action_names import reference
from .events import lane, receive
from roboeden.stages.skill_learning.practice.client import send
from .leads import dispatch
from .monitor import publish
from .planning import schedule
from .simulation import finish, propose
from .store import init, scene_data
from .watchdog import audit
from .service import heartbeat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("board", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    init(root, args.board, 3, True)
    (root / "model-policy.toml").write_bytes(CONFIG.read_bytes())
    models = load_models(root / "model-policy.toml")
    s = read_json(root / "state.json")
    assert not s["scene"]["verified"]
    t = time()
    schedule(root, s, models)
    dispatch(root, s, models)
    publish(root, s)
    initial = len(s["jobs"])
    sid = s["scene"]["id"]
    jobs = [j for j in s["jobs"].values() if j["scene"] == sid]
    assert 1 <= len(jobs) <= s["scene"]["seats"] and all(
        set(a["operators"]).isdisjoint(b["operators"]) for a, b in combinations(jobs, 2)
    )
    # Replace one action with a more precise observed description. This scenario
    # does not rely on a model choosing any particular first task.
    jid = next(k for k, j in s["jobs"].items() if len(j["operators"]) >= 2)
    j = s["jobs"][jid]
    sid = j["scene"]
    run = lane(root, s, j)
    packet = j["packet"]
    assert set(packet) == {"task", "sequence"}
    old = scene_data(root, s, sid)
    name = packet["sequence"][0]
    send(run, "action_started", dict(action=reference(packet["sequence"], 0)))
    write_atomic(
        run / "first-attempt.json",
        dict(
            status="failed", token_usage=dict(development_tokens=dict(total_tokens=23))
        ),
    )
    send(
        run,
        "action_attempt",
        dict(action=reference(packet["sequence"], 0), evidence="first-attempt.json"),
    )
    replacement = name.rstrip(".") + " using the clearance confirmed in the trial."
    propose(root, s, jid, 0, 1, [replacement])
    receive(root, s, models)
    new = scene_data(root, s, sid)
    assert old["draft"] != new["draft"] and j["working_on"] == replacement
    assert [x for x in old["draft"]["tasks"] if x["task_name"] != j["task"]] == [
        x for x in new["draft"]["tasks"] if x["task_name"] != j["task"]
    ]
    schedule(root, s, models)
    dispatch(root, s, models)
    publish(root, s)
    assert initial <= len(s["jobs"]) <= s["scene"]["seats"] and not s["scene"]["verified"]
    revised_live = read_json(root / "public/live.json")
    (mark,) = revised_live["scene"]["working_edges"]
    assert mark["job"] == jid and mark["action"] == replacement
    write_atomic(root / "revised-overlay.json", mark)
    # A mismatched claim must not open a slot.
    write_atomic(
        root / "verified-replays" / jid / "bad.json",
        dict(verdict="pass", assignment="stale"),
    )
    receive(root, s, models)
    assert j["status"] == "active"
    finish(root, s, jid)
    receive(root, s, models)
    assert j["status"] == "accepted" and len(s["scene"]["verified"]) == len(
        set(j["operators"])
    )
    schedule(root, s, models)
    dispatch(root, s, models)
    publish(root, s)
    still_active = sum(x["status"] == "active" for x in s["jobs"].values())
    assert still_active <= s["scene"]["seats"]
    if still_active < s["scene"]["seats"]:
        reserved = set(s["jobs"])
        schedule(root, s, models)
        assert s["jobs"].keys() == reserved
    # Re-read durable state; repeated delivery must not count the acceptance twice.
    s = read_json(root / "state.json")
    before = digest(s)
    receive(root, s, models)
    assert digest(s) == before
    # Leave one reported active action in each scene for human review.
    scene = s["scene"]["id"]
    peer = next(
        x for x in s["jobs"].values() if x["scene"] == scene and x["status"] == "active"
    )
    send(
        lane(root, s, peer),
        "action_started",
        dict(action=reference(peer["packet"]["sequence"], 0)),
    )
    receive(root, s, models)
    heartbeat(root, "idle", 60)
    normal = audit(root)
    late = audit(root, now=time() + 605)
    assert (
        normal["checks"][0]["status"] == "running"
        and late["checks"][0]["status"] == "overdue"
        and late["investigations"]
    )
    heartbeat(root, "completed_mock_check", 60)
    audit(root)
    publish(root, s)
    live = read_json(root / "public/live.json")
    work = next(v for v in live["jobs"] if v["id"] == jid)
    assert work["usage"]["total"] == 23 + len(j["operators"]) * 18
    assert live["scene"]["version"] == s["scene"]["version"]
    assert len(live["scene"]["working_edges"]) == 1
    assert all(w["job"] != jid for w in live["scene"]["working_edges"])
    write_atomic(
        root / "validation.json",
        dict(
            simulation=True,
            validated=True,
            elapsed_seconds=round(time() - t, 2),
            initial_assignments=initial,
            final_assignments=len(s["jobs"]),
            accepted=jid,
            revised_scene=sid,
            revisited_action=name,
            current_action_after_edit=replacement,
            elapsed_token_source="synthetic fixture",
            task_tokens=work["usage"]["total"],
            unallocated_tokens=work["usage"]["unallocated"],
            watchdog_injected_seconds=605,
            investigations=len(late["investigations"]),
        ),
    )
    print(root / "validation.json")


if __name__ == "__main__":
    main()
