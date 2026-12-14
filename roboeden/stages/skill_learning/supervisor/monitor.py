"""Publish immutable graph pages first, then a small atomic live dashboard feed."""

from base64 import b64encode
import os
from roboeden.stages.task_imagination.reporting.views import render_view
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from .store import scene_data
from .telemetry import usage
from .development import first_completions
from .projection import working_edges
from roboeden.stages.task_imagination.task_graph.routes import development_routes
from .events import lane


def publish(root, state):
    public = root / "public"
    public.mkdir(exist_ok=True)
    sc = state["scene"]
    sid = sc["id"]
    key = sc["version"]
    url = f"{sid}-{key}-live-v4.html"
    graph = scene_data(root, state, sid)["graph"]
    # Only eligible routes enter the queue. Already-satisfied tasks are not queued.
    eligible, covered = development_routes(graph, sc["pinned"], {j["task"] for j in state["jobs"].values()} | set(sc["accepted"]))
    if not (public / url).exists():
        image = (
            root / sc["board"] / "observations" / sid / "agentview.png"
        ).read_bytes()
        page = render_view(
            "unified_states.html",
            report_kind="supervisor",
            development=False,
            graph_version=key,
            eligible_tasks=sorted(eligible),
            scenes=[
                dict(
                    graph,
                    image="data:image/png;base64," + b64encode(image).decode(),
                )
            ],
        )
        atomic_text(public / url, page)
    status = dict.fromkeys(eligible, "queued")
    status.update(
        {
            j["task"]: (
                j["status"] if j["status"] in ("active", "paused") else "queued"
            )
            for j in state["jobs"].values()
            if j["status"] != "accepted"
        }
    )
    status.update(dict.fromkeys(sc["accepted"], "accepted"))
    from roboeden.stages.skill_learning.campaign.start import process_identity

    exited = {
        jid
        for jid, j in state["jobs"].items()
        if j["status"] == "active"
        and j.get("start_ticks")
        and process_identity(j["pid"]) != j["start_ticks"]
    }
    prelaunch_exits = {
        jid for jid in exited if not state["simulation"] and not state["jobs"][jid].get("events")
        and not any((lane(root, state, state["jobs"][jid]) / ".codex/sessions").glob("*/*/*/rollout-*.jsonl"))
    }
    notices = root / "recovery-alerts.json"
    recovery_notices = read_json(notices).get("alerts", {}) if notices.exists() else {}
    holds = {
        jid
        for jid, j in state["jobs"].items()
        if (j.get("host_interruption") or j.get("resume_incident") or j.get("provider_wait")
            or (j.get("rework") or {}).get("stage") == "host")
    }
    summary = dict(
        task_status=status,
        covered_sequences=covered,
        id=sid,
        version=key,
        graph=url,
        working_edges=working_edges(
            graph, {k: j for k, j in state["jobs"].items() if k not in exited | holds}
        ),
        seats=sc["seats"],
        verified=len(sc["verified"]),
        accepted=sc["accepted"],
    )
    completion_times = sorted(first_completions(state["jobs"].values()).values())
    task_ids = {t["name"]: t["id"] for t in graph["tasks"]}
    audit = root / "audit.json"
    write_atomic(
        public / "live.json",
        dict(
            mode="simulation" if state["simulation"] else "stage3",
            scene=summary,
            selection=state.get("selection"),
            order=[
                k
                for k in state["order"]
                if k not in {j["task"] for j in state["jobs"].values()}
            ],
            jobs=[
                dict(
                    id=k,
                    task_id=task_ids[j["task"]],
                    scene=j["scene"],
                    task=j["packet"]["task"],
                    status=(
                        "waiting_provider_quota" if j["status"] == "active" and j.get("provider_wait")
                        else "resume_pending" if j["status"] == "active" and j.get("resume_incident") and k not in exited
                        else "waiting_recovery"
                        if k in exited | holds and j["status"] == "active"
                        else j["status"]
                    ),
                    startup_exit=k in prelaunch_exits,
                    provider_wait=j.get("provider_wait"),
                    pause=j.get("pause"),
                    recovery_notice=recovery_notices.get(k)
                    if recovery_notices.get(k, {}).get("relay_ticks")
                    == j.get("start_ticks")
                    else None,
                    rework=j.get("host_interruption") or j.get("rework"),
                    l5_ended=j.get("l5_ended", False),
                    sequence=j["packet"]["sequence"],
                    working_on=j.get("working_on"),
                    usage=usage(root, state, j, completion_times=completion_times),
                )
                for k, j in state["jobs"].items()
            ],
            events=state["journal"][-80:],
            audit=read_json(audit) if audit.exists() else None,
        ),
    )
    index = public / "index.html"
    html = render_view("supervisor.html")
    if not index.exists() or index.read_text() != html:
        atomic_text(index, html)


def atomic_text(path, text):
    tmp = path.with_suffix(".pending")
    tmp.write_text(text)
    os.replace(tmp, path)
