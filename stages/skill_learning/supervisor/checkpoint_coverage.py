"""Match development receipts to checkpoint candidates without authorizing a restore."""

import json
from hashlib import sha256


def coverage(run, activity, recovered=None):
    from .contract import evidence

    confirmed = [e for e in activity if e["kind"] == "action_completed"]
    candidates = {}
    for path in sorted(run.glob("host*/checkpoints/*/checkpoint.json")):
        try:
            if path.resolve() != path.absolute():
                continue
            manifest = path.with_name("manifest.json")
            physics = path.with_name("physics.bin")
            if manifest.is_symlink() or physics.is_symlink() or not physics.is_file():
                continue
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != json.loads(manifest.read_bytes())["checkpoint.json"]:
                continue
            observation = json.loads(raw)["observation_id"]
            if observation:
                candidates.setdefault(observation, []).append(str(path.parent.relative_to(run)))
        except (OSError, KeyError, ValueError, TypeError):
            continue
    best = None
    after = 0
    for index, row in reversed(list(enumerate(confirmed))):
        try:
            rec = json.loads(evidence(run, row["receipt"]).read_bytes())
            obs = rec["final_observation_id"]
            replacement = (recovered or {}).get(row["receipt"]["sha256"])
            if replacement:
                try:
                    rebuilt = json.loads(evidence(run, replacement["receipt"]).read_bytes())
                    snapshot = evidence(run, replacement["checkpoint"])
                    evidence(run, replacement["evidence"])
                    target = rebuilt["final_observation_id"]
                    if str(snapshot.parent.relative_to(run)) in candidates.get(target, []):
                        obs = target
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # Fall back to the original exact observation, never a step number.
            if obs in candidates:
                after = index + 1
                best = dict(action=row["reference"], observation=obs, candidates=candidates[obs])
                break
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return dict(latest_matched=best, confirmed_after_match=[
        e["reference"] for e in confirmed[after:]
    ])


def gap_retry_key(run, job):
    """One diagnostic continuation for a verifiable mismatch, not permission to replay."""
    from .contract import evidence

    rows = [e for e in job.get("activity", []) if e["kind"] == "action_completed"]
    if not rows or not job.get("working_on") or job["working_on"] == {"phase": "l5"}:
        return None
    match = coverage(run, rows, job.get("recovered_checkpoints"))
    gap = match["confirmed_after_match"]
    if not gap:
        return None
    try:
        for row in rows[-len(gap):]:
            evidence(run, row["receipt"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return rows[-1]["receipt"]["sha256"]


def record_rebuild(run, job, event):
    """Record an alternative restore point for a confirmed prefix, never a new edge."""
    from .contract import evidence

    rows = [e for e in job.get("activity", []) if e["kind"] == "action_completed"]
    original = next((e for e in rows if e["receipt"]["file"] == event["restores"]), None)
    if not original or job.get("status") != "active" or job.get("working_on") == {"phase": "l5"}:
        raise ValueError("Identify an already confirmed milestone in this active development assignment")
    checked = evidence(run, original["receipt"])
    receipt = evidence(run, event["receipt"])
    cp = evidence(run, event["checkpoint"])
    proof = evidence(run, event["evidence"])
    rec = json.loads(receipt.read_bytes())
    target = rec.get("final_observation_id")
    if (receipt.parent.parent != (run / "host/control/logs").resolve()
            or receipt.name != "result.json" or rec.get("action_id") != receipt.parent.name
            or rec.get("status") != "completed" or rec.get("command_outcome_unknown") is not False
            or not rec.get("executions") or not target or receipt.stat().st_mtime < checked.stat().st_mtime
            or receipt == checked or proof in (checked, receipt, cp)
            or any(row["receipt"] == event["receipt"] for row in rows)
            or cp.name != "checkpoint.json" or cp not in run.glob("host*/checkpoints/*/checkpoint.json")
            or json.loads(cp.read_bytes()).get("observation_id") != target):
        raise ValueError("Recovery needs its own known controller successor, matching checkpoint and outcome evidence")
    key = original["receipt"]["sha256"]
    record = {k: event[k] for k in ("receipt", "checkpoint", "evidence")}
    # Reuse the same manifest and candidate checks as continuation construction.
    match = coverage(run, [original], {key: record})["latest_matched"]
    if (not match or match["observation"] != target
            or str(cp.parent.relative_to(run)) not in match["candidates"]):
        raise ValueError("Recovery checkpoint does not match the verified physical successor")
    job.setdefault("recovered_checkpoints", {})[key] = record
    return {"original_action": original["reference"], "restored_observation": target}
