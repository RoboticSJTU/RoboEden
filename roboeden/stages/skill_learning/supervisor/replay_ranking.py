"""Replay seat decisions only. Never dispatch, run acceptance or modify a shared product."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

from roboeden.stages.task_imagination.infra.model_config import load_models
from roboeden.stages.task_imagination.infra.model_request import (
    read_visuals,
    request_fingerprint,
    request_json,
    visual_identity,
)
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.task_imagination.task_graph.routes import development_routes
from .planning import catalog, reserve, schedule
from .store import ROOT, init, save, scene_data

BASE = ROOT / "roboeden/stages/task_imagination/baselines/v1"


def frozen_transport(source):
    def replay(prompt, image, _folder, model, max_tokens, timeout, *, reasoning_effort):
        expected = request_fingerprint(
            prompt,
            visual_identity(read_visuals(image)),
            model,
            max_tokens,
            reasoning_effort,
        )
        for p in sorted(source.glob("requests/supervisor/*/response.json")):
            record = read_json(p)
            if record["input_sha256"] == expected:
                return record["result"]
        raise ValueError("No matching recorded supervisor response for this input")

    return replay


def publish_scenario(root, state, job):
    if not state["simulation"] or job["status"] != "reserved":
        raise ValueError("Expected an unlaunched replay reservation")
    jid = next(k for k, v in state["jobs"].items() if v is job)
    job.update(status="accepted", published_product="hypothetical:" + job["task"])
    state["scene"]["accepted"].append(job["task"])
    state["scene"]["verified"].update(
        {op: {"job": jid, "hypothetical": True} for op in job["operators"]}
    )
    save(root, state, "hypothetical_publication", job=jid, task=job["task"])


def latest(state):
    return next(e for e in reversed(state["journal"]) if e["event"] == "ranked")


def run_scene(root, board, record, probe, transport):
    sid = record["scene_id"]
    baseline = BASE / sid
    for f in record["files"].values():
        if hashlib.sha256((BASE / f["path"]).read_bytes()).hexdigest() != f["sha256"]:
            raise ValueError("Official baseline checksum mismatch")
    tasks = read_json(baseline / "tasks.json")[0]["tasks"]
    allowed = [t for t in tasks if t["name"] not in record["excluded_from_handoff"]]
    if read_json(board / "tasks.json")[0]["tasks"] != allowed or read_json(
        board / "joint_generation" / sid / "response.json"
    )["result"] != read_json(baseline / "sequences.json"):
        raise ValueError("Board does not match the official handoff")

    init(root, board, 3, simulation=True)
    state = read_json(root / "state.json")
    graph = scene_data(root, state, sid)["graph"]
    current, covered = development_routes(graph)
    models = load_models()
    catalog(root, state, current, models, transport, joint=False)
    initial = deepcopy(state)

    def tick(r, st):
        schedule(r, st, models, transport, joint=False)

    tick(root, state)
    cold = deepcopy(state["journal"])
    result = {
        "scene": sid,
        "models": models,
        "files": record["files"],
        "instructions": {n: r["task"] for n, r in current.items()},
        "excluded": record["excluded_from_handoff"],
        "covered_sequences": covered,
        "cold": cold,
    }
    if probe not in current:
        result["external_publication"] = "covered_sequence" if probe in covered else "ignored_other_scene"
        return result

    def completion_scenario(r, st, target):
        events = []
        while not any(j["task"] == target for j in st["jobs"].values()):
            # A reproducible hypothetical finish order, not a duration prediction.
            job = next(v for v in st["jobs"].values() if v["status"] == "reserved")
            publish_scenario(r, st, job)
            tick(r, st)
            events.append(job["task"])
        selected = next(j for j in st["jobs"].values() if j["task"] == target)
        before = latest(st)
        publish_scenario(r, st, selected)
        cursor = len(st["journal"])
        tick(r, st)
        after_events = st["journal"][cursor:]
        after = next(e for e in after_events if e["event"] == "ranked")
        return {
            "prior_completions": events,
            "before": before,
            "after": after,
            "refill": [e["task"] for e in after_events if e["event"] == "reserved"],
            "final": latest(st),
        }

    result["natural"] = completion_scenario(root, state, probe)
    if probe not in [e.get("task") for e in cold if e["event"] == "reserved"]:
        # Independent cold-start counterfactual, preserving the unmodified model prior.
        other = root / "conditional"
        init(other, board, 3, simulation=True)
        conditional = read_json(other / "state.json")
        conditional["scene"]["capability_catalog"] = initial["scene"][
            "capability_catalog"
        ]
        reserve(other, conditional, probe, current[probe], {"counterfactual": True})
        tick(other, conditional)
        result["conditional_cold"] = deepcopy(conditional["journal"])
        result["conditional"] = completion_scenario(other, conditional, probe)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("boards", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--replay-from", type=Path, help="Reuse fingerprint-matched model responses"
    )
    parser.add_argument("--probe", default="put_away_buses")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for record in read_json(BASE / "manifest.json")["scenes"]:
        sid = record["scene_id"]
        transport = (
            frozen_transport(args.replay_from / sid)
            if args.replay_from
            else request_json
        )
        result = run_scene(
            args.output / sid, args.boards / sid, record, args.probe, transport
        )
        write_atomic(args.output / sid / "comparison.json", result)


if __name__ == "__main__":
    main()
