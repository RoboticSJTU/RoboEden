"""Continuously review evidence and prepare model-assisted task choices for a campaign."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
from functools import partial
from importlib import import_module
from inspect import signature
import json
from pathlib import Path
import time

from roboeden.stages.skill_learning.seed.task_planner.development_coordinator import validate_specification_proposal
from roboeden.services.scene_tools.revise_operator_specification import create_revision_callback

from roboeden.services.prompts import render_prompt

from roboeden.stages.skill_learning.campaign.versions import design_snapshot
from .observe import observe_campaign, review_skill_applicability, select_pending_tasks
from roboeden.stages.task_imagination.infra.model_config import add_model_options, load_models
from roboeden.stages.task_imagination.infra.model_request import request_json
from .progress import publish_blocker_review
from roboeden.stages.task_imagination.proposal.revision import bind_revision_evidence
from roboeden.stages.skill_learning.edge_io import mirror_cases, read_json, write_atomic
from .feasibility import pending_feasibility_review, review_feasibility
from .redesign import redesign_task


def model_call(transport, settings, image, directory, instructions, brief, *, visuals=()):
    prompt = {"system": instructions, "user": json.dumps(brief, ensure_ascii=False)}
    if visuals:
        prompt["evidence_images"] = list(visuals)
    args = (prompt, image, directory / str(time.time_ns()), settings["model"], 16000, 600)
    effort = settings["reasoning_effort"]
    if transport is not request_json:
        try:
            signature(transport).bind(*args, reasoning_effort=effort)
        except TypeError:
            if effort != "default":
                raise ValueError("Custom transport must accept reasoning_effort or use effort 'default'") from None
            return transport(*args)
    return transport(*args, reasoning_effort=effort)


def revise_receipt(board, receipt, choose):
    result = read_json(receipt)
    request = result["revision_request"]
    scene = request["original_contract"]["scene_id"]
    version = f"revision-{time.time_ns()}"
    try:
        graph = design_snapshot(board)["graph"]
        edge_id = int(str(request["original_contract"]["operator_id"]).removeprefix("E"))
        edge = next(edge for edge in graph["edges"] if edge["id"] == edge_id)
        lane = receipt.parent.parent
        assigned_task = read_json(lane / "edge-plan.json")["task"]
        task = next(task for task in graph["tasks"] if task["name"] == assigned_task)
        document = read_json(board / "joint_generation" / scene / "response.json")
        original = document.get("result", document)
        selected = next(row for row in original["tasks"] if row["task_name"] == task["name"])
        evidence = bind_revision_evidence(request["evidence"])
        images = [entry for entry in evidence if entry.get("content_type", "").startswith("image/")]
        answer = choose(board / "model-requests" / version, render_prompt("campaign/revision.md.j2"),
                        dict(task=selected, failed_edge=edge, predicates=original["predicates"],
                             objects=original["objects"], request=request, evidence=evidence),
                        visuals=images)
        if answer["updated_task"] is None:
            if answer.get("alternate_route"):
                write_atomic(board / "route-proposals" / f"{version}.json",
                             dict(graph_version=request["original_graph_version"], operator_id=f"E{edge_id}",
                                  task=task["name"], run=lane.name,
                                  attempt=receipt.name.removesuffix(".receipt.json") + ".json",
                                  physical_acceptance="pending", model=answer))
            raise ValueError(answer["reason"])
        revised = deepcopy(original)
        revised["tasks"][original["tasks"].index(selected)] = answer["updated_task"]
        revised["predicates"].extend(answer.get("added_predicates", []))
        callback = create_revision_callback(board, board.with_name(board.name + "-versions"), scene,
                                            lambda _: revised, lambda _: version)
        proposal = validate_specification_proposal(callback(request), request)
    except (KeyError, OSError, RuntimeError, StopIteration, TypeError, ValueError) as error:
        result.update(status="revision_blocked", revision_error=str(error))
    else:
        result.update(status="pending_new_graph_acceptance", revision_proposal=proposal)
    write_atomic(receipt, result)


def assigned_lanes(board):
    return {(board / entry["run"]).resolve().name: (board / entry["run"]).resolve()
            for entry in read_json(board / "assignments.json")["assigned"]}


def pending_model_work(board, lanes, ranking, choose_for):
    feasibility = pending_feasibility_review(board)
    if feasibility:
        yield "feasibility", partial(review_feasibility, board, feasibility, choose_for("feasibility"))
    for request in sorted((board / "task-redesign").glob("*.request.json"), key=lambda file: file.stat().st_mtime):
        if not request.with_name(request.name.replace(".request.json", ".decision.json")).is_file():
            yield "redesign", partial(redesign_task, board, request, choose_for("redesign"))
            break
    fingerprint = ranking["ranking_input_sha256"]
    if ranking["ranking_after"] and not (board / "model-replans" / f"{fingerprint}.json").is_file():
        yield "queue", partial(select_pending_tasks, board, ranking, partial(
            choose_for("replan"), board / "model-requests" / "queue" / fingerprint, render_prompt("campaign/replan.md.j2")))
    diary = read_json(board / "review-status.json")["diary"]
    for entry in diary:
        filename = f"{entry['capability_version']}-{entry['edge_id']}"
        if not (board / "skill-reclassifications" / f"{filename}.json").is_file():
            lane = lanes[entry["acceptance"]["attempt"].split("/", 1)[0]]
            yield "skill", partial(review_skill_applicability, board, lane, entry, partial(
                choose_for("skill"), board / "model-requests" / "skills" / filename, render_prompt("campaign/skill.md.j2")))
            break
    for lane in lanes.values():
        waiting = next((trial for trial in sorted((lane / "failure-review").glob("*.receipt.json"))
                        if read_json(trial)["status"] == "revision_requested"), None)
        if waiting:
            yield "revision", partial(revise_receipt, board, waiting, choose_for("revision"))
            break
    for request in sorted((board / "blocker-reviews").glob("*.request.json"), key=lambda file: file.stat().st_mtime,
                          reverse=True):
        if not request.with_name(request.name.replace(".request.json", ".decision.json")).is_file():
            yield "blocker", partial(publish_blocker_review, board, request, partial(
                choose_for("blocker"), board / "model-requests" / "blockers" / request.name, render_prompt("campaign/blocker.md.j2")))
            break


def watch(board, alternates=(), *, choose=None, choose_for=None, poll=5, once=False):
    if choose is not None and choose_for is None:
        choose_for = lambda role: choose
    boards = [board, *alternates]
    scene = read_json(board / "campaign.json")["scene_id"]
    if any(read_json(other / "campaign.json")["scene_id"] != scene for other in alternates):
        raise ValueError("Alternate boards must use the same physical scene")
    pending, retry_after = {}, {}
    with (board / "watch.lock").open("a") as lock, ThreadPoolExecutor(max_workers=3) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (board / "pause-feedback.request").exists():
            for key, future in list(pending.items()):
                if future.done():
                    try:
                        future.result()
                    except Exception as error:
                        print(f"{key[1]} failed: {type(error).__name__}", flush=True)
                        retry_after[key] = time.monotonic() + 60
                    pending.pop(key)
            for current in boards:
                try:
                    if current != board:
                        mirror_cases(board / "experience_registry", current / "experience_registry")
                    lanes = assigned_lanes(current)
                    ranking = observe_campaign(current, list(lanes.values()))
                    if current != board:
                        mirror_cases(current / "experience_registry", board / "experience_registry")
                    if choose_for:
                        for kind, work in pending_model_work(current, lanes, ranking, choose_for):
                            key = current, kind
                            if key not in pending and time.monotonic() >= retry_after.get(key, 0):
                                pending[key] = pool.submit(work)
                except (KeyError, OSError, RuntimeError, ValueError, TypeError) as error:
                    if once:
                        raise
                    print(f"Campaign observation failed for {current.name}: {type(error).__name__}", flush=True)
            if once:
                for future in pending.values():
                    future.result()
                return
            time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("--alternate-board", type=Path, action="append", default=[])
    add_model_options(parser)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model-request", metavar="MODULE:CALLABLE")
    parser.add_argument("--poll", type=float, default=5)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.poll <= 0 or (not args.image and (args.model or args.model_request or args.reasoning_effort)):
        parser.error("Use a positive interval and provide --image for model feedback")
    adapter = request_json
    if args.model_request:
        module, separator, name = args.model_request.partition(":")
        if not separator or not module or not name:
            parser.error("--model-request expects MODULE:CALLABLE")
        adapter = getattr(import_module(module), name)
    choose_for = None
    if args.image:
        models = load_models(args.model_config, model=args.model, reasoning_effort=args.reasoning_effort)
        choose_for = lambda role: partial(model_call, adapter, models[role], args.image.resolve())
    watch(args.board.resolve(), [path.resolve() for path in args.alternate_board],
          choose_for=choose_for, poll=args.poll, once=args.once)


if __name__ == "__main__":
    main()
