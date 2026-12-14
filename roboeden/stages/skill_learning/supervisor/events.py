"""Receive ordered Lead events and trusted replay records; persist decisions before acknowledgment."""

import time

from roboeden.stages.skill_learning.practice import products
from roboeden.stages.skill_learning.practice.replay import assess, host_interruption

from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.task_imagination.infra.model_request import request_json
from roboeden.stages.skill_learning.edge_io import digest as file_hash
from roboeden.stages.skill_learning.edge_io import read_json
from . import limits as budget
from . import scene_edits
from .acceptance import accept
from .action_names import locate
from .contract import evidence
from .development import complete, planning_followup
from .mailbox import acknowledge
from .revision import revise
from .store import ROOT, save


def lane(root, state, j):
    return (
        (root / "simulated-leads")
        if state["simulation"]
        else ROOT / "runs/task_development"
    ) / j["lane"]


def handle(root, state, jid, run, path, models, transport):
    job = state["jobs"][jid]
    event = read_json(path)
    if not isinstance(event, dict):
        raise ValueError("Expected an event object")
    if event.get("assignment") != digest(job["packet"]):
        raise ValueError("Feedback references a stale packet")
    inventory, category = event.get("action_skills"), event.get("category")
    if inventory is not None and (
        not isinstance(inventory, list)
        or not all(isinstance(v, str) and v.strip() for v in inventory)
    ):
        raise ValueError("Expected a snapshot of registered skill names")
    if category is not None and not (isinstance(category, str) and category.strip()):
        raise ValueError("Expected an action category")
    context = dict(
        category=category,
        action_skills=sorted(set(inventory)) if inventory is not None else None,
    )
    kind = event["kind"]
    if kind == "recovery_checkpoint":
        from .checkpoint_coverage import record_rebuild
        return kind, record_rebuild(run, job, event)
    if kind == "recovery_requested":
        reason = event.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise ValueError("Describe the blocker in at most 1000 characters")
        evidence(run, event["evidence"])
        if event["evidence"]["sha256"] == job.get("last_restart_evidence"):
            raise ValueError("Previously tried this recovery; supply new diagnostic evidence")
        if not job.get("start_ticks") or job["status"] != "active":
            raise ValueError("Recovery requires an active assigned seat")
        job["restart_request"] = dict(ticks=job["start_ticks"], reason=reason, evidence=event["evidence"])
        return kind, {"reason": reason}
    if kind == "recovery_ready":
        if not job.get("resume_incident") or event.get("incident") != job["resume_incident"]:
            raise ValueError("Acknowledge the current continuation incident")
        job.pop("resume_incident")
        return "same_seat_resumed", {}
    if kind.startswith("reconstruction_"):
        return scene_edits.handle(root, state, jid, run, kind, event)
    if "model_revision" in job:
        if kind in {"sync_product", "action_started", "chain_change", "l5_started", "l5_submit"}:
            try:
                scene_edits.require_current(state, job)
            except ValueError:
                scene_edits.gate(root, job, True)
                raise
        if kind in {"action_attempt", "action_completed"} and (edit := state["scene"].get("model_edit")
                or state["scene"].get("published_edit")) and (not edit.get("revision")
                or edit["revision"] != job["model_revision"]):
            if job.get("model_decisions", {}).get(edit["id"]) != "unrelated":
                raise ValueError("Action held for reconstruction; inspect the notice")
    managed = "product_base" in job
    if managed and (
        kind in ("action_started", "l5_started")
        or kind == "chain_change"
        and event.get("working_on") is not None
    ):
        token = event.get("checkpoint")
        if not token or token != job.get("ready_checkpoint"):
            raise ValueError("Synchronize the current product before beginning work")
        job.pop("ready_checkpoint")
    if kind == "l5_submit":
        previous = job.get("rework", {})
        if (
            not job.get("l5_ended")
            and previous.get("stage") in {"action", "planner", "evidence", "host"}
            and previous.get("replay") == event.get("replay")
        ):
            return ("host_recovery" if previous["stage"]=="host" else "rework_required"), {"rework": previous}
        try:
            finding = assess(root, state, jid, run, event, models, transport)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            # A malformed or stale submission is not a verdict on the robot.
            finding = dict(
                stage="submission",
                reason=str(exc),
                at_call=None,
                next="Inspect the original planner evidence and repair the submission. Do not replay unknown motion.",
            )
        if finding is None:
            job.pop("host_interruption", None)
            job.pop("rework", None)
            outcome, details = "reviewed", {}
        else:
            outcome, details = "rework_required", {"rework": finding}
            if finding["stage"]=="host":
                outcome="host_recovery"
            job["rework"] = dict(**finding, review_id=path.name)
            if finding["stage"] not in {"submission", "host"}:
                job.pop("l5_ended", None)

    elif kind == "sync_product":
        if not managed:
            raise ValueError(
                "Restart on the supervised Stage 3 for product synchronization"
            )
        latest = products.sync(root, job, run, event.get("resolved_revision"))
        job["ready_checkpoint"] = path.name
        job.pop("l5_product", None)
        job.pop("l5_ended", None)
        outcome, details = "synchronized", dict(version=latest)
    elif kind == "task_paused":
        reason = event["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Explain why the complete goal cannot be achieved")
        evidence(run, event["evidence"])
        details = dict(reason=reason, evidence=event["evidence"])
        details = budget.hold(root, job, run, details)
        outcome = "paused"
    elif event["kind"] in ("l5_started", "l5_finished"):
        starting = event["kind"] == "l5_started"
        if not starting and job.get("working_on") != {"phase": "l5"}:
            raise ValueError("No full-chain independent test is active")
        if managed:
            if starting:
                job.pop("host_interruption", None)
                job.pop("rework", None)
                job["l5_model"] = job.get("model_revision")
                job["l5_epoch"] = path.stat().st_mtime
                job["l5_event"] = path.name
                job["l5_product"] = products.revision(
                    products.snapshot(run / "agent_generated")
                )
            elif products.revision(
                products.snapshot(run / "agent_generated")
            ) != job.get("l5_product"):
                raise ValueError(
                    "Product changed during independent testing; restart L5"
                )
            job["l5_ended"] = not starting
        job["working_on"] = {"phase": "l5"} if starting else None
        job.setdefault("activity", []).append(
            dict(
                kind=event["kind"],
                assignment=event["assignment"],
                time=path.stat().st_mtime,
                reference=job["working_on"],
                experience=len(state["scene"]["verified"]),
            )
        )
        details = dict(product=job.get("l5_product"))
        outcome = event["kind"]
    elif kind == "action_completed":
        details = complete(job, run, event, path.stat().st_mtime)
        outcome = kind
    elif event["kind"] in ("action_started", "action_attempt"):
        step = locate(job["packet"]["sequence"], event["action"]) + 1
        op = job["operators"][step - 1]
        trial = None
        if event["kind"] == "action_attempt":
            if managed and job.get("working_on") != event["action"]:
                raise ValueError(
                    "Report action_started on the synchronized product first"
                )
            trial = read_json(evidence(run, event["evidence"]))
            if not isinstance(trial, dict) or not isinstance(
                trial.get("token_usage", {}), dict
            ):
                raise ValueError("Invalid attempt receipt")
        job.setdefault("activity", []).append(
            dict(
                kind=event["kind"],
                **context,
                step=step,
                operator=op,
                action=job["packet"]["sequence"][step - 1],
                reference=event["action"],
                assignment=event["assignment"],
                time=path.stat().st_mtime,
                experience=len(state["scene"]["verified"]),
                trial=trial,
                **({"attempt_evidence": event["evidence"]} if trial is not None else {}),
            )
        )
        job.pop("l5_ended", None)
        job["working_on"] = event["action"]
        if kind == "action_started":
            job.pop("host_interruption", None)
            job.pop("rework", None)
        details = dict(step=step, action=job["packet"]["sequence"][step - 1])
        if followup := planning_followup(trial):
            details["diagnostic"] = followup
        outcome = event["kind"]
    elif event["kind"] != "chain_change":
        raise ValueError(
            "Lead may propose edits; only an independent assessor can accept"
        )
    else:
        details = revise(root, state, jid, event, run, models, transport)
        job.pop("l5_ended", None)
        job["working_on"] = event["working_on"]
        if event["working_on"] is not None:
            step = locate(job["packet"]["sequence"], event["working_on"]) + 1
            job.setdefault("activity", []).append(
                dict(
                    kind="action_started",
                    **context,
                    step=step,
                    operator=job["operators"][step - 1],
                    action=job["packet"]["sequence"][step - 1],
                    reference=event["working_on"],
                    assignment=digest(job["packet"]),
                    time=time.time(),
                    experience=len(state["scene"]["verified"]),
                    trial=None,
                )
            )
        else:
            job.setdefault("activity", []).append(
                dict(
                    kind="scope_ended",
                    assignment=digest(job["packet"]),
                    reference=None,
                    time=time.time(),
                )
            )
        outcome = "revised"
    return outcome, details


def ready_for_rereview(root, jid, job, run, path):
    """Revisit only the original host-held submission when its evidence becomes reviewable."""
    hold = job.get("rework", {})
    if not (hold.get("stage") == "host" and hold.get("review_id") == path.name
            and job.get("l5_ended") and job.get("l5_product")
            and job.get("acks", {}).get(path.name, {}).get("status") == "host_recovery"):
        return False
    event = read_json(path)
    lease = hold.get("lease", "")
    if (not lease or "/" in lease or not (root / "gpu/reconciled" / (lease + ".json")).is_file()
            or event.get("kind") != "l5_submit" or event.get("replay") != hold.get("replay")):
        return False
    try:
        record = read_json(root / "gpu/replays" / (lease + ".json"))
        if (record.get("replay") != hold["replay"] or record["ticket"].get("lease") != lease
                or record["ticket"].get("lane") != job["task"] or record.get("status") != "interrupted"
                or record["started_at"] < job["l5_epoch"]):
            return False
        return host_interruption(root, job, hold["replay"], run=run, jid=jid, event=event) is None
    except (OSError, KeyError, TypeError, ValueError):
        return False


def receive(root, state, models, transport=request_json):
    policy = budget.settings(root)
    if (edit := state["scene"].get("model_edit")) and state["jobs"][edit["owner"]]["status"] in {"paused", "accepted"}:
        save(root, state, "model_cancelled", id=scene_edits.cancel(root, state))
    for jid, job in state["jobs"].items():
        if job["status"] in {"paused", "accepted"}:
            continue
        run = lane(root, state, job)

        reason = budget.check(root, state, job, run, policy)
        if reason:
            save(root, state, "paused", job=jid, **budget.hold(root, job, run, reason))
            continue
        if job.get("working_on") == {"phase": "l5"} and not job.get("host_interruption"):
            issue = host_interruption(root, job)
            if issue:
                acknowledge(run, "host-recovery.json", {"status": "host_recovery", **issue})
                job["host_interruption"] = issue
                save(root, state, "host_recovery", job=jid, **issue)
        for path in sorted((run / "supervisor-outbox").glob("*.json")):
            if path.is_symlink() or path.parent.is_symlink():
                continue
            fingerprint = file_hash(path)
            if path.name in job["events"]:
                if job["events"][path.name] != fingerprint:
                    if job.setdefault("tampering", {}).get(path.name) != fingerprint:
                        job["tampering"][path.name] = fingerprint
                        save(
                            root,
                            state,
                            "immutable_event_changed",
                            job=jid,
                            source=path.name,
                        )
                elif not (
                    run / "supervisor-inbox" / path.name
                ).exists() and path.name in job.get("acks", {}):
                    acknowledge(run, path.name, job["acks"][path.name])
                if job.get("rework", {}).get("review_id") == path.name and not (run/"supervisor-inbox/l5-review.json").exists():
                    acknowledge(run, "l5-review.json", job["acks"][path.name])
                if fingerprint != job["events"][path.name] or not ready_for_rereview(root, jid, job, run, path):
                    continue
                # Keep the immutable input; publish the second decision through the normal path.
            try:
                outcome, details = handle(
                    root, state, jid, run, path, models, transport
                )
            except (KeyError, ValueError, TypeError, OSError) as err:
                outcome = "feedback_rejected"
                details = {"error": str(err)}
            if (outcome not in {"feedback_rejected", "recovery_requested"}
                    and path.stat().st_mtime >= job.get("resumed_epoch", 0)):
                job.pop("quota_delay", None)
                # An existing run-local client may predate the explicit ready event.
                if job.get("resume_incident") and outcome in {
                    "action_started", "action_attempt", "action_completed", "l5_started",
                    "l5_finished", "reviewed", "revised", "synchronized",
                }:
                    job.pop("resume_incident")
            job["events"][path.name] = fingerprint
            ack = dict(
                status=outcome,
                sequence=job["packet"]["sequence"],
                assignment=digest(job["packet"]),
                error=details.get("error"),
                **({"diagnostic": details["diagnostic"]} if "diagnostic" in details else {}),
                **({"rework": job["rework"]} if outcome in {"rework_required","host_recovery"} else {}),
                **({"reconstruction": details} if outcome.startswith("model_") else {}),
                product=job.get("l5_product")
                if outcome.startswith("l5_")
                else job.get("product_base"),
            )
            job.setdefault("acks", {})[path.name] = ack
            save(root, state, outcome, job=jid, source=path.name, **details)
            if outcome in {"rework_required","host_recovery"}:
                acknowledge(run, "l5-review.json", ack)
            acknowledge(run, path.name, ack)
            if job["status"] == "paused":
                break
            if outcome == "action_attempt":
                reason = budget.check(root, state, job, run, policy)
                if reason:
                    save(
                        root,
                        state,
                        "paused",
                        job=jid,
                        **budget.hold(root, job, run, reason),
                    )
                    break
        if job["status"] == "paused":
            continue
        # The trusted inbox is NOT mounted in any lead's sandbox.
        for path in sorted((root / "verified-replays" / jid).glob("*.json")):
            key = "review/" + path.name
            if key in job["events"]:
                continue
            review = {}
            try:
                reason = budget.check(root, state, job, run, policy)
                if reason:
                    save(
                        root,
                        state,
                        "paused",
                        job=jid,
                        **budget.hold(root, job, run, reason),
                    )
                    break
                review = read_json(path)
                accept(root, state, jid, run, review)
                outcome = "accepted"
                details = {}
            except (KeyError, ValueError, TypeError, OSError) as err:
                outcome = "acceptance_rejected"
                details = {"error": str(err)}
                if isinstance(review, dict) and job.get("l5_event") and job["l5_event"] == review.get("l5_event"):
                    job["rework"] = dict(stage="publication",reason=str(err),at_call=None,
                        next="Inspect the frozen product and acceptance evidence; resolve the conflict and retest when needed.",
                        review_id=key)
                    details["rework"] = job["rework"]
            acknowledge(run, "l5-review.json", dict(status=outcome, **details))
            job["events"][key] = file_hash(path)
            save(root, state, outcome, job=jid, source=key, **details)
            if outcome == "accepted":
                break
