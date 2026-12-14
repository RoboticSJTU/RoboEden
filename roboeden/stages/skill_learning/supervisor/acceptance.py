"""Validate an independent replay before publishing any product or task success."""

from roboeden.stages.skill_learning.practice import products
from roboeden.stages.skill_learning.practice.l5_contract import decision, successor

from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.skill_learning.edge_io import read_json
from .contract import evidence


def accept(root, state, jid, run, review):
    """Only a trusted external assessor can attest the replay; lead prose is never experience."""
    job = state["jobs"][jid]
    if (
        review.get("assignment") != digest(job["packet"])
        or review.get("job") != jid
        or review.get("verdict") != "pass"
        or review.get("environment")
        != ("simulation" if state["simulation"] else "stage3")
    ):
        raise ValueError(
            "Independent replay verdict does not match this job and sequence"
        )
    if "model_revision" in job:
        from .scene_edits import require_current

        require_current(state, job)
        if job.get("l5_model") != job["model_revision"]:
            raise ValueError(
                "L5 evidence belongs to a different reconstruction revision"
            )
    c0 = read_json(evidence(run, review["initial"]))
    obs = c0["observation_id"]
    if (c0.get("checkpoint") != "C0" and c0.get("step_index") != 0) or not obs.endswith(
        ":0"
    ):
        raise ValueError("Expected an independent replay from C0")
    original = job["packet"]["sequence"]
    modern = review.get("schema") == "instruction_v2"
    if modern:
        chronology = review["chronology"]
    else:
        # Immutable historical attestations were issued against positional steps.
        refs = review["steps"]
        if (
            not isinstance(refs, list)
            or len(refs) != len(original)
            or any(
                step["action"] != action or not step["receipts"]
                for action, step in zip(original, refs)
            )
        ):
            raise ValueError("Receipt sequence differs from the original attestation")
        chronology = [ref for step in refs for ref in step["receipts"]]
    ids, moved = set(), []
    for ref in chronology:
        path = evidence(run, ref)
        key = path.parent.name
        if (
            path.parent.parent != run.resolve() / "host/control/logs"
            or path.name != "result.json"
            or key in ids
        ):
            raise ValueError("Unverified or repeated runtime action")
        ids.add(key)
        obs, executed = successor(read_json(path), key, obs)
        moved.append(executed)
    if not moved or not any(moved):
        raise ValueError("Empty replay")
    proven = list(range(len(original)))
    exact = proven
    if modern:
        verdict = review["instruction_review"]
        if decision(verdict, original, moved) is not None:
            raise ValueError("Task instruction was not verified")
        matches = sorted(verdict["matches"], key=lambda m: m["after_call"])
        proven = [m["reference"] - 1 for m in matches]
        # Unordered semantic matches predict skill reuse, not identical merged graph edges.
        if proven != exact or len(matches) != sum(moved):
            exact = []
    if review["final_observation_id"] != obs or not review["evidence"]:
        raise ValueError("Terminal evidence is not bound to the final observation")
    for ref in review["evidence"]:
        evidence(run, ref)
    if "product_base" in job:
        if not job.get("l5_ended") or review.get("l5_event") != job.get("l5_event"):
            raise ValueError("No completed independent L5 on the current product")
        job["published_product"] = products.promote(
            root, job, run, review.get("product"), review_id=digest(review)
        )
    sc = state["scene"]
    job["published_references"] = proven
    for index in exact:
        sc["verified"][job["operators"][index]] = dict(
            job=jid, review_sha256=digest(review)
        )
    sc["accepted"].append(job["task"])
    job.pop("rework", None)
    job["status"] = "accepted"
    job["working_on"] = None
