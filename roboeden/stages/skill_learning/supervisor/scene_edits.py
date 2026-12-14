"""Serialize model corrections and coordinate their adoption at safe action boundaries."""

from hashlib import sha256
from uuid import uuid4

from roboeden.stages.skill_learning.practice import reconstruction as models
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.skill_learning.execution.gpu_lease import active_tickets
from .mailbox import acknowledge


def checkout(root, state, job, run, source):
    sc = state["scene"]
    if not sc.get("model_revision"):
        sc["model_revision"] = models.initialize(root, source)
    models.pin(root, run, sc["model_revision"])
    job["model_revision"] = sc["model_revision"]
    if edit := sc.get("model_edit"):
        notify(root, job, run, edit, "editing")


def gate(root, job, closed):
    path = root / "gpu/model-holds" / sha256(job["task"].encode()).hexdigest()
    if closed:
        write_atomic(
            path, {"reason": "Read the reconstruction notice before physical work"}
        )
    else:
        path.unlink(missing_ok=True)


def notify(root, job, run, edit, status):
    impact = job.setdefault("model_decisions", {}).get(edit["id"])
    notice = dict(**edit, status=status, impact=impact)
    acknowledge(run, "reconstruction-" + edit["id"] + ".json", notice)
    acknowledge(run, "reconstruction.json", notice)
    # Every recipient must classify the correction before another physical command.
    gate(root, job, status != "cancelled" and impact != "unrelated")


def broadcast(root, state, edit, status):
    from .events import lane

    for j in state["jobs"].values():
        if j["status"] in {"launch_pending", "active"} and "model_revision" in j:
            notify(root, j, lane(root, state, j), edit, status)


def cancel(root, state):
    edit = state["scene"].pop("model_edit")
    broadcast(root, state, edit, "cancelled")
    return edit["id"]


def require_current(state, job):
    sc = state["scene"]
    if sc.get("model_edit") or job.get("model_revision") != sc.get("model_revision"):
        raise ValueError(
            "Wait for model publication; then stop the old host and send reconstruction_sync"
        )


def handle(root, state, jid, run, kind, data):
    job, sc = state["jobs"][jid], state["scene"]
    if "model_revision" not in job:
        raise ValueError("This job has no versioned scene model")
    edit = sc.get("model_edit")
    if kind == "reconstruction_begin":
        require_current(state, job)
        files, reason = data["files"], data["reason"]
        if (
            not isinstance(files, list)
            or not files
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError(
                "Declare the affected files and the observed reconstruction defect"
            )
        edit = dict(
            id=uuid4().hex,
            owner=jid,
            base=sc["model_revision"],
            files=sorted({models.key(f) for f in files}),
            reason=reason,
        )
        sc["model_edit"] = edit
        job.setdefault("model_decisions", {})[edit["id"]] = "related"
        broadcast(root, state, edit, "editing")
        return "model_editing", edit
    if kind == "reconstruction_sync":
        if edit:
            raise ValueError("Another correction is still in progress")
        if job["model_revision"] != sc["model_revision"]:
            gate(root, job, True)
            status = root / "gpu/status.json"
            tickets = active_tickets(read_json(status)) if status.exists() else []
            if (
                (run / "session.json").exists()
                or any(t["lane"] == job["task"] for t in tickets)
            ):
                raise ValueError(
                    "Stop the previous host under a host-stop lease before reconstruction_sync"
                )
            models.pin(root, run, sc["model_revision"])
            job["model_revision"] = sc["model_revision"]
            job.pop("l5_ended", None)
            job.pop("ready_checkpoint", None)
        gate(root, job, False)
        return "model_synchronized", {"revision": job["model_revision"]}
    latest = edit or sc.get("published_edit")
    if not latest or data.get("id") != latest["id"]:
        raise ValueError("Unknown or stale correction ID")
    if kind == "reconstruction_impact":
        impact = data.get("impact")
        if impact not in ("related", "unrelated") or jid == latest["owner"]:
            raise ValueError(
                "Peer impact must be related or unrelated to the current action"
            )
        if (
            not job.get("working_on")
            or job.get("working_on") == {"phase": "l5"}
            or job["model_revision"] != latest["base"]
        ):
            impact = "related"
        job.setdefault("model_decisions", {})[latest["id"]] = impact
        notify(root, job, run, latest, "editing" if edit else "published")
        return "model_impact", {"id": latest["id"], "impact": impact}
    if not edit or jid != edit["owner"]:
        raise ValueError("Only the notifying Lead may close its active correction")
    if kind == "reconstruction_cancel":
        return "model_cancelled", {"id": cancel(root, state)}
    if kind != "reconstruction_publish":
        raise ValueError("Unknown reconstruction event")
    version = models.publish(root, run, edit)
    sc.update(model_revision=version, published_edit=dict(**edit, revision=version))
    sc.pop("model_edit")
    broadcast(root, state, sc["published_edit"], "published")
    return "model_published", {"id": edit["id"], "revision": version}
