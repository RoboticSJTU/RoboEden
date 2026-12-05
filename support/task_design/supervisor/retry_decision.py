"""Bind an operator's new continuation decision to one failed relay generation."""

import hashlib
import json


def approved(root, jid, job):
    case = root / "recovery" / jid / str(job["start_ticks"])
    ticket = case / "operator-retry.json"
    if not ticket.is_file():
        return False
    grant = json.loads(ticket.read_bytes())
    name = grant.get("decision", "")
    if not name.endswith(".json") or "/" in name or name in {".", ".."}:
        return False
    path = root / "operator-decisions" / jid / name
    if not path.is_file() or path.is_symlink():
        return False
    raw = path.read_bytes()
    decision = json.loads(raw)
    return (
        grant.get("relay") == [job["pid"], job["start_ticks"]]
        and grant.get("sha256") == hashlib.sha256(raw).hexdigest()
        and decision.get("kind") == "operator_authorization"
        and decision.get("job") == jid
        and bool(decision.get("next"))
    )
