"""Turn a finished independent planner run into a trusted, visually reviewed L5 verdict."""

import json
from pathlib import Path
from uuid import uuid4

from roboeden.stages.task_imagination.proposal.observation import CameraView
from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.skill_learning.edge_io import (
    digest as file_hash,
)
from roboeden.stages.skill_learning.edge_io import (
    inside,
    read_json,
    write_atomic,
)

from .reconciled_replay import planner_closed
from .l5_contract import decision, matches_call, receipt_order, successor

HERE = Path(__file__).parent


def host_interruption(root, job, replay=None, *, run=None, jid=None, event=None):
    # Only the host ledger can distinguish interrupted infrastructure from bad Lead input.
    if "l5_epoch" not in job:
        return None
    for entry in (root / "gpu/replays").glob("*.json"):
        lifecycle = read_json(entry)
        if (
            lifecycle["ticket"]["lane"] == job["task"]
            and (replay is None or lifecycle["replay"] == replay)
            and lifecycle["started_at"] >= job["l5_epoch"]
            and lifecycle["status"] == "interrupted"
        ):
            proof = root / "gpu/reconciled" / entry.name
            if proof.is_file():
                verified = read_json(proof)
                ids = verified.get("receipts")
                if (verified.get("ticket") == lifecycle["ticket"] and ids
                        and verified.get("verdict", "missing") is None):
                    if lifecycle.get("terminal_file_present"):
                        continue
                    if (run is not None and event is not None and verified.get("job") == jid
                            and receipt_order(event, len(ids)) == ids
                            and planner_closed(run, lifecycle["replay"])):
                        continue  # Late evidence may enter assessment; this is not a pass.
            return dict(
                stage="host",
                at_call=None,
                replay=lifecycle["replay"],
                lease=lifecycle["ticket"]["lease"],
                reason=lifecycle["reason"],
                next="Host recovery owns the interrupted replay. Preserve receipts; never author the planner's final record or replay unknown motion.",
            )


def assess(root, state, jid, run, event, models, transport):
    job = state["jobs"][jid]
    issue = host_interruption(root, job, event["replay"], run=run, jid=jid, event=event)
    if issue:
        return issue
    if not job.get("l5_ended") or not job.get("l5_product"):
        raise ValueError("Finish L5 on the frozen product before submitting evidence")
    folder = inside(run.resolve(), event["replay"])
    if (
        folder.parent != run.resolve() / "planner-runs"
        or (folder / "operator_contract.json").exists()
    ):
        raise ValueError("Expected a fresh whole-task planner-runs/<id> directory")

    def source(name):
        return inside(folder, name)

    initial = read_json(source("input.json"))
    final = read_json(source("result.json"))
    calls = read_json(source("actions.json"))
    session = read_json(source("session.json"))
    if (
        initial.get("instruction") != job["packet"]["task"]
        or initial.get("step_index") != 0
        or not initial["observation_id"].endswith(":0")
        or final.get("execution_mode") != "whole_task_benchmark"
        or final.get("action_count") != len(calls)
        or not final.get("thread_id")
        or session.get("thread_id") != final["thread_id"]
        or source("input.json").stat().st_mtime < job["l5_epoch"]
    ):
        raise ValueError("Wrong task, start, planner run, time or terminal status")
    if final.get("status") == "stopped" and final.get("outcome_source") in {
        "planner",
        "host",
    }:
        unknown = (
            final.get("action_outcome_unknown") or final["outcome_source"] == "host"
        )
        return dict(
            stage="evidence" if unknown else "planner",
            at_call=None,
            replay=event["replay"],
            reason=f"Independent run stopped: {final.get('reason') or 'no reason recorded'}",
            next=(
                "Reconcile the last controller receipt and idle state. Never repeat an unknown motion."
                if unknown
                else "Inspect the planner stop against the last verified observation before retesting."
            ),
        )
    if final.get("status") != "completed" or final.get("outcome_source") != "planner":
        raise ValueError("No independent planner completion")
    from .controller_calls import bind
    calls, ids, omitted = bind(root, run, job, event, calls)

    def ref(path):
        return dict(file=str(path.relative_to(run.resolve())), sha256=file_hash(path))

    views = []
    evidence = []

    def image(label, path):
        if path.suffix.lower() != ".png" or not path.is_file():
            raise ValueError("Missing original RGB evidence")
        views.append(CameraView(label, path))
        evidence.append(ref(path))

    for camera, path in initial["images"].items():
        image("C0 / " + camera, inside(source("initial"), path))
    if not views:
        raise ValueError("No initial views")
    obs = initial["observation_id"]
    timeline, moved, observations = [], [], []
    for ordinal, (item, call) in enumerate(zip(ids, calls, strict=True), 1):
        path = inside(run.resolve(), f"host/control/logs/{item}/result.json")
        rec = read_json(path)
        matches_call(call, rec, job["l5_epoch"])
        obs, executed = successor(rec, item, obs)
        timeline.append(ref(path))
        moved.append(executed)
        observations.append(
            {"call": ordinal, "skill": call["tool"], "status": rec["status"]}
        )
        if not rec.get("final_images") and executed:
            raise ValueError("Missing original post-action images")
        for field, label in (
            ("before_return_images", "before protected return"),
            ("final_images", "final"),
        ):
            for entry in rec.get(field) or []:
                image(
                    f"Call {ordinal} / {label} / " + entry["camera_id"],
                    inside(path.parent, entry["file"]),
                )
    if not any(moved):
        raise ValueError("No independently executed action; inspect original evidence")
    request_dir = root / "requests/l5_review" / uuid4().hex
    brief = dict(
        instruction=job["packet"]["task"],
        reference_only=job["packet"]["sequence"],
        chronology=observations,
        pre_controller_rejections=omitted,
    )
    prompt = dict(
        system=(HERE / "prompts/l5_review.md").read_text()
        + "\n"
        + (HERE / "guidance/l5_review.md").read_text(),
        user=json.dumps(brief),
    )
    verdict = transport(
        prompt, views, request_dir, max_tokens=2500, timeout=300, **models["l5_review"]
    )
    issue = decision(verdict, job["packet"]["sequence"], moved)
    if issue is not None:
        return dict(
            **issue,
            goal=verdict["goal"],
            order=verdict["order"],
            replay=event["replay"],
            receipt=ids[issue["at_call"] - 1] if issue.get("at_call") else None,
            assessment=str(request_dir.relative_to(root)),
        )
    receipt = dict(
        job=jid,
        assignment=digest(job["packet"]),
        product=job["l5_product"],
        l5_event=job["l5_event"],
        environment="simulation" if state["simulation"] else "stage3",
        verdict="pass",
        initial=ref(source("input.json")),
        schema="instruction_v2",
        chronology=timeline,
        pre_controller_rejections=omitted,
        instruction_review=verdict,
        final_observation_id=obs,
        evidence=[
            *evidence,
            ref(source("actions.json")),
            ref(source("result.json")),
            ref(source("session.json")),
        ],
        assessment=str(request_dir.relative_to(root)),
    )
    write_atomic(
        root / "verified-replays" / jid / (request_dir.name + ".json"), receipt
    )
