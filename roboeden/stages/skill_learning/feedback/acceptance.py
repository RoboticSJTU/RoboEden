"""Validate whole-task replay against the approved C0 and terminal."""

import json
from pathlib import Path

from roboeden.stages.task_imagination.task_graph.predicates import parse_expression
from roboeden.stages.skill_learning.edge_io import digest, inside, read_json


REPLAY_PENDING = "Latest edge passed; whole-task acceptance is pending"


def terminal_review(run, request, score, expected, terminal):
    conditions = score["conditions"]
    if not request.get("images") or score.get("verdict") != "pass":
        return False
    if "target" in request:
        target = request["target"]
        requested = {row["id"] for row in target["conditions"]}
        verified = {row["id"] for row in conditions if row.get("verdict") == "pass"}
        received = parse_expression(target["target_state"])
    else:
        if request.get("target_node") != terminal:
            return False
        for image in request["images"]:
            file = inside(run, image["file"])
            if not file.is_file() or digest(file) != image["sha256"]:
                return False
        received = parse_expression(request["target_state"])
        terms = expected[1:] if expected[0] == "and" else [expected]
        requested = {repr(term) for term in terms}
        verified = {repr(parse_expression(row["id"])) for row in conditions if row.get("verdict") == "pass"}
    required = len(expected) - 1 if expected[0] == "and" else 1
    return received == expected and requested == verified and len(verified) == len(conditions) == required


def terminal_receipt_review(run, plan, expected, report, review, observation):
    """Validate a terminal assessment bound to an ordered replay receipt chain."""
    request, score = review["request"], review["result"]
    route, receipts = report.get("route", []), report.get("action_receipts", [])
    if (report.get("terminal") != plan["terminal"] or not receipts or len(route) != len(receipts)
            or request.get("operator_id") != route[-1] or review.get("action_receipt") != receipts[-1]
            or score.get("verdict") != "pass" or not request.get("images")):
        return False
    if "target_node" in request and request["target_node"] != plan["terminal"]:
        return False
    if "target_state" in request and parse_expression(request["target_state"]) != expected:
        return False
    conditions = score["conditions"]
    terms = expected[1:] if expected[0] == "and" else [expected]
    if (len(conditions) != len(terms) or
            {repr(parse_expression(row["condition"])) for row in conditions if row.get("verdict") == "pass"}
            != {repr(term) for term in terms}):
        return False
    for image in request["images"]:
        file = inside(run, image["path"])
        if not file.is_file() or digest(file) != image["sha256"]:
            return False
    for relative in receipts:
        path = inside(run, relative)
        if path.name != "result.json" or path.parent.parent != run / "host/control/logs":
            return False
        result = read_json(path)
        next_observation = result.get("final_observation_id", "")
        if (result.get("action_id") != path.parent.name or result.get("status") != "completed"
                or result.get("command_outcome_unknown") is not False
                or result.get("input_observation_id") != observation or not result.get("executions")
                or not next_observation.startswith(observation.split(":")[0] + ":")):
            return False
        steps = result.get("action_steps")
        if (type(steps) is not int or steps <= 0
                or int(next_observation.split(":")[1]) - int(observation.split(":")[1]) != steps):
            return False
        observation = next_observation
    return observation == request["observation_id"]


def replay_passes(run, plan, expected, result):
    if (result.get("status") not in {"accepted", "passed", "completed"}
            or result.get("graph_version") != plan["graph_version"]
            or result.get("failed_conditions") != []):
        return False
    if not result.get("initial_checkpoint") or not result.get("independent_assessment"):
        return False
    if result.get("original_report"):
        original = inside(run, result["original_report"])
        if not original.is_file() or digest(original) != result.get("original_report_sha256"):
            return False
    c0 = inside(run, result["initial_checkpoint"])
    assessment = inside(run, result["independent_assessment"])
    if not c0.is_file() or not assessment.is_file():
        return False
    start, review = read_json(c0), read_json(assessment)
    observation = start.get("observation_id", "")
    if start.get("checkpoint") != "C0" or not observation.endswith(":0"):
        return False
    restoration = result.get("restoration")
    if restoration:
        if isinstance(restoration, dict):
            if "action_receipts" not in result or restoration.get("operation") != "restore":
                return False
            with inside(run, result["restoration_log"]).open(encoding="utf-8") as events:
                if not any(json.loads(event) == restoration for event in events if event.strip()):
                    return False
        else:
            restoration = read_json(inside(run, restoration))
        restored = restoration.get("observation_id", "")
        if (not start.get("state_id") or restoration.get("restored_from_state_id") != start["state_id"]
                or restoration.get("step_index") != 0 or not restored.endswith(":0")):
            return False
        observation = restored
    obs = result.get("final_observation_id")
    request = review["request"]
    if not obs or obs != request["observation_id"] or obs.split(":")[0] != observation.split(":")[0]:
        return False
    if "action_receipts" not in result and (request.get("target") or request.get("target_node")):
        return terminal_review(run, request, review["result"], expected, plan["terminal"])
    return terminal_receipt_review(run, plan, expected, result, review, observation)


def terminal_expression(run, plan):
    witness = run / plan.get("witness_path", "route-witness.json")
    return (read_json(witness)["route"][-1]["target_state"] if witness.is_file()
            else plan["edges"][-1]["contract"]["target_state"])


def whole_task_acceptance(run, plan):
    expected = parse_expression(terminal_expression(run, plan))
    for path in sorted(run.glob("c0-route/**/verification.json"), key=lambda file: file.stat().st_mtime, reverse=True):
        try:
            if replay_passes(run, plan, expected, read_json(path)):
                return str(path.relative_to(run))
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            continue
    return None


def slot_plan(slot):
    run = Path(slot["run"])
    plan = read_json(run / "edge-plan.json")
    if slot.get("continuation"):
        scope = run / "route-trials" / slot["continuation"]
        if (scope / "edge-plan.json").is_file():
            plan = read_json(scope / "edge-plan.json")
            plan["witness_path"] = str((scope / "route-witness.json").relative_to(run))
    return plan
