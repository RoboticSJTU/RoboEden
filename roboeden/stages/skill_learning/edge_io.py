"""Prepare and publish the evidence boundary used before each Stage 3 edge."""

import argparse
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from time import time_ns

from roboeden.services.functions.edge_experience import experience_context, register_edge


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Evidence is outside the campaign: " + str(name))
    return path


def _file_fingerprint(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


# Local Linux filesystems may quantize ctime: two writes within one clock tick
# can have the same size, mtime and ctime. Use a conservative two-second
# window (also covers whole-second timestamps); never remember a digest first
# observed in that window, even if the next read occurs much later.
_MIRROR_SETTLE_NS = 2_000_000_000


def _checked_digest(path, fingerprint):
    result = digest(path)
    if _file_fingerprint(path) != fingerprint:
        raise ValueError("Evidence changed during verification: " + str(path))
    return result


_settled_digest = lru_cache(maxsize=262_144)(_checked_digest)


def _mirror_digest(path):
    fingerprint = _file_fingerprint(path)
    if time_ns() - fingerprint[-1] <= _MIRROR_SETTLE_NS:
        return _checked_digest(path, fingerprint)
    return _settled_digest(path, fingerprint)


def copy_once(source, target, *, digest_file=digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    if digest_file(source) != digest_file(target):
        raise ValueError("An immutable evidence path was reused: " + str(target))


def mirror_cases(source, destination):
    """Copy evidence before exposing the corresponding immutable case to a worker."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    for path in sorted((source / "cases").glob("*.json")):
        case = read_json(path)
        for attempt in case["attempts"]:
            for reference in attempt["evidence"]:
                proof = inside(source, reference["file"])
                if _mirror_digest(proof) != reference["sha256"]:
                    raise ValueError("Invalid evidence digest: " + reference["file"])
                copy_once(proof, inside(destination, reference["file"]), digest_file=_mirror_digest)
        copy_once(path, inside(destination, path.relative_to(source)), digest_file=_mirror_digest)


def edge_scope(run, edge_id, plan_path="edge-plan.json"):
    plan = read_json(inside(run, plan_path))
    selected = [record for record in plan["edges"] if record["edge_id"] == edge_id]
    if len(selected) != 1:
        raise ValueError("The edge must be unique in the assigned route")
    edge, = selected
    if (edge["scene_id"], edge["graph_version"]) != (plan["scene_id"], plan["graph_version"]):
        raise ValueError("Edge and assigned graph versions differ")
    return edge


def evidence_files(run, names, *, require_files=False):
    files = set()
    for name in names:
        path = inside(run, name)
        if path.is_dir():
            members = [member for member in path.rglob("*") if member.is_file()]
        else:
            members = [path]
        if require_files and (not members or not all(member.is_file() for member in members)):
            raise ValueError(f"Missing or empty evidence: {name}")
        files.update(str(inside(run, member).relative_to(run)) for member in members)
    return files


def prepare_edge(run, edge_id, plan_path="edge-plan.json"):
    """Capture all currently available cases, including past trials of this edge."""
    run = Path(run).resolve()
    feedback_file = run / "feasibility-feedback" / "latest.json"
    feedback = read_json(feedback_file) if feedback_file.is_file() else None
    if feedback and feedback.get("action") == "human_infeasible":
        raise ValueError("The human stopped this task as infeasible. Preserve its existing evidence.")
    edge = edge_scope(run, edge_id, plan_path)
    registry = run / "experience_registry"
    cases = experience_context(registry, edge, mode="all")
    for case in cases:
        for proof in case["evidence"]:
            proof["path"] = str(Path(proof["path"]).relative_to(run))
        case["case_file"] = str(Path("experience_registry") / case["case_file"])
        if case.get("new_capability"):
            skill = case["new_capability"]
            skill["implementation"] = str(Path("experience_registry") / skill["implementation"])
    receipt = dict(mode="all", edge=edge, prepared_at_ns=time.time_ns(),
                   case_count=len(cases), cases=cases)
    if feedback:
        receipt["development_feedback"] = feedback
    destination = run / "edge-context" / f"{edge_id}-{receipt['prepared_at_ns']}.json"
    write_atomic(destination, receipt)
    return destination


def validate_attempt(run, attempt):
    """Reject planner claims without physically bound, separately assessed evidence."""
    run = Path(run).resolve()
    edge = edge_scope(run, attempt["edge_id"], attempt.get("edge_plan", "edge-plan.json"))
    statuses = {"accepted", "failed", "uncertain"}
    if attempt["status"] not in statuses:
        raise ValueError("Unknown attempt disposition")
    if not isinstance(attempt["attempt_id"], str) or not attempt["attempt_id"].strip():
        raise ValueError("An attempt identity is required")
    proofs = evidence_files(run, attempt["evidence"])
    if not attempt.get("action_receipt") and attempt["status"] != "accepted":
        source_path = inside(run, attempt["source_assessment"])
        assessment = read_json(source_path)
        result, request = assessment["result"], assessment["request"]
        image_hashes = {digest(inside(run, name)) for name in proofs
                        if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}}
        observed_hashes = {image["sha256"] for image in request["images"]}
        source_ids = {edge["edge_id"], f"{edge['edge_id']}-source"}
        if (request.get("operator_id") not in source_ids or not request.get("observation_id")
                or result.get("verdict") not in {"pass", "fail", "uncertain"}
                or not result.get("conditions") or not observed_hashes
                or not observed_hashes <= image_hashes):
            raise ValueError("A pre-action failure needs actual source RGB and its bound visual assessment")
        proofs.add(attempt["source_assessment"])
        return edge, proofs
    action_path = inside(run, attempt["action_receipt"])
    if not action_path.is_relative_to(run / "host/control/logs") or action_path.name != "result.json":
        raise ValueError("Expected the original simulator action receipt")
    action = read_json(action_path)
    if not action.get("action_id") or action_path.parent.name != action["action_id"]:
        raise ValueError("Action receipt identity mismatch")
    proofs.add(attempt["action_receipt"])
    if attempt["status"] != "accepted":
        return edge, proofs
    assessment_path = inside(run, attempt["acceptance"])
    assessment = read_json(assessment_path)
    result, request = assessment["result"], assessment["request"]
    checks = result["conditions"]
    if (action.get("status") != "completed" or not action.get("executions")
            or result["verdict"] != "pass" or not checks
            or any(check["verdict"] != "pass" for check in checks)
            or not request.get("observation_id")
            or request["observation_id"] != action.get("final_observation_id")):
        raise ValueError("Edge acceptance must bind a passed actual-image review to the physical endpoint")
    proofs.add(attempt["acceptance"])
    return edge, proofs


def publish_attempt(run, registry, evidence_file):
    """Archive an evidence-checked attempt with the scope pinned before development."""
    run, registry = Path(run).resolve(), Path(registry).resolve()
    attempt = read_json(inside(run, evidence_file))
    edge, proof_names = validate_attempt(run, attempt)
    packet = read_json(inside(run, attempt["context"]))
    previous_context = packet["edge"]
    if packet["mode"] != "all" or previous_context != edge:
        raise ValueError("Attempt has no matching all-experience input")
    capability = attempt.get("new_capability") if attempt["status"] == "accepted" else None
    implementation = None
    if capability:
        implementation = inside(run, capability["implementation"])
        if (not implementation.is_relative_to(run / "agent_generated")
                or digest(implementation) != capability["capability_version"]):
            raise ValueError("The versioned skill implementation must match the reported hash")
        if not any(inside(run, name).is_relative_to(run / "skill-diary") for name in proof_names):
            raise ValueError("A new capability needs its skill diary in the attempt evidence")
        proof_names.add(capability["implementation"])
        capability = dict(capability, source_path=capability["implementation"])
    evidence = []
    for name in sorted(proof_names):
        path = inside(run, name)
        sha256 = digest(path)
        relative = Path("evidence") / sha256[:2] / f"{sha256}{path.suffix}"
        copy_once(path, registry / relative)
        evidence.append(dict(file=str(relative), sha256=sha256))
        if path == implementation:
            capability["implementation"] = str(relative)
    scope = dict(edge)
    if attempt.get("skill"):
        scope["skill"] = attempt["skill"]
    case = dict(edge=scope, run_id=f"{run.name}-{attempt['attempt_id']}",
                transfer_notes=attempt.get("transfer_notes", []),
                attempts=[dict(status=attempt["status"], observed_outcome=attempt["observed_outcome"],
                               evidence=evidence, context_count=packet["case_count"])])
    if capability:
        case["new_capability"] = capability
    try:
        return register_edge(registry, case)
    except FileExistsError as error:
        existing = Path(error.filename2 or error.filename)
        if read_json(existing) != case:
            raise
        return existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("run", type=Path)
    prep.add_argument("edge")
    prep.add_argument("--plan", default="edge-plan.json", help="Run-relative plan for a versioned alternate")
    publish = sub.add_parser("archive")
    publish.add_argument("run", type=Path)
    publish.add_argument("registry", type=Path)
    publish.add_argument("evidence_file", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare_edge(args.run, args.edge, args.plan))
    else:
        print(publish_attempt(args.run, args.registry, args.evidence_file))


if __name__ == "__main__":
    main()
