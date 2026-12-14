"""Select work from verified experience and reserve unknown merged operators transactionally."""

import json
from uuid import uuid4

from roboeden.services.prompts import render_prompt
from roboeden.stages.skill_learning.practice import products

from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.task_imagination.infra.model_request import request_json
from roboeden.stages.skill_learning.edge_io import read_json
from roboeden.stages.task_imagination.scheduling.batch_selection import bundle_options
from roboeden.stages.task_imagination.task_graph.routes import development_routes
from roboeden.stages.task_imagination.scheduling.seat_ranking import (
    catalog_input, checked_catalog, checked_families, parallel_claims,
    parallel_conflicts, rank, step_keys,
)
from .store import save, scene_data


def ask(
    root,
    role,
    models,
    brief,
    views,
    *,
    scope=None,
    template="system",
    transport=request_json,
):
    prompt = {
        "system": render_prompt(f"campaign/{role}/{template}.md.j2"),
        "user": json.dumps(brief, ensure_ascii=False),
    }
    if scope is not None:
        prompt["local_sequence"] = scope
    return transport(
        prompt,
        views,
        root / "requests" / role / uuid4().hex,
        max_tokens=16000,
        timeout=600,
        **models[role],
    )


def catalog(root, state, rows, models, transport, *, joint=True):
    sc = state["scene"]
    previous = sc.get("capability_catalog", {})
    inputs = [sc["version"], sc["pinned"], sorted(rows), models["supervisor"]]
    source = digest([*inputs, "joint"] if joint else inputs)
    if source != previous.get("source"):
        known = previous.get("labels", {})
        brief, missing = catalog_input(rows, known)
        image = root / sc["board"] / "observations" / sc["id"] / "agentview.png"
        if joint:
            if missing:
                answer = ask(root, "supervisor", models, brief, image,
                             template="label_families", transport=transport)
                known = checked_families(answer, missing, known)
            result = {"labels": known}
        else:
            answer = ask(root, "supervisor", models, brief, image, transport=transport)
            result = checked_catalog(answer, rows, missing, known)
        previous = sc["capability_catalog"] = dict(source=source, **result)
        save(root, state, "capabilities_reviewed", source=source)
    return previous


def add_reservation(state, key, row):
    sc = state["scene"]
    jid = uuid4().hex[:16]
    state["jobs"][jid] = {
        "scene": sc["id"],
        "task": key,
        "status": "reserved",
        "lane": "supervisor-" + state["id"] + "-" + jid,
        "version": sc["version"],
        "path": row["path"],
        "packet": {"task": row["task"], "sequence": row["sequence"]},
        "operators": row["operators"],
        "capability_steps": step_keys(row),
        "events": {},
    }
    return jid


def reserve(root, state, key, row, decision):
    """Persist one reservation for a historical replay."""
    jid = add_reservation(state, key, row)
    save(root, state, "reserved", job=jid, task=key, decision=decision)


def published_edges(root, scene):
    """Credit earlier edge publications while their reconstruction and skill still match."""
    pointer = root / "shared-product.json"
    if not pointer.is_file():
        return []
    product = read_json(pointer)
    entries = [
        entry
        for entry in product.get("edges", {}).values()
        if entry["model_revision"] == scene.get("model_revision")
    ]
    if not entries:
        return []
    current = products.load(root, product["version"])
    return [
        entry
        for entry in entries
        if products.revision({path: current[path] for path in entry["files"] if path in current})
        == entry["skill_version"]
    ]


def schedule(root, state, models, transport=request_json, *, joint=True):
    sc = state["scene"]
    assigned = {j["task"] for j in state["jobs"].values()} | set(sc["accepted"])
    if joint:
        from .peer_revision import review
        review(root, state, assigned, models, transport)
    routes_now, covered = development_routes(scene_data(root, state, sc["id"])["graph"], sc["pinned"], assigned)
    if sc.get("covered_sequences") != covered:
        sc["covered_sequences"] = covered
        save(root, state, "sequence_coverage_checked", covered=covered)
    pending = {k: v for k, v in routes_now.items() if k not in assigned}
    if not pending and not sc.get("capability_catalog"):
        state["order"] = []
        return
    policy = catalog(root, state, routes_now, models, transport, joint=joint)
    labels = policy["labels"]
    for row in pending.values():
        row["families"] = [labels[k] for k in step_keys(row)]
    released = published_edges(root, sc)
    active = []
    shared = {labels[entry["step_key"]] for entry in released if entry["step_key"] in labels}
    for job in state["jobs"].values():
        if job["status"] == "paused":
            continue
        keys = job.get("capability_steps")
        if keys is None:
            row = routes_now[job["task"]]
            if row["sequence"] != job["packet"]["sequence"]:
                raise ValueError("Cannot match historical job to its labelled route")
            keys = step_keys(row)
        families = [labels[k] for k in keys]
        if job["status"] == "accepted":
            if job.get("published_product"):
                shared.update(
                    families[i] for i in job.get("published_references", range(len(families)))
                )
        else:
            active.append(
                {
                    "task": job["task"],
                    "instruction": job["packet"]["task"],
                    "operators": job["operators"],
                    "families": families,
                }
            )
    verified = {
        op
        for op, proof in sc["verified"].items()
        if state["jobs"].get(proof["job"], {}).get("published_product")
    }
    verified.update(entry["operator"] for entry in released)
    if joint:
        schedule_joint(root, state, models, transport, pending, active, shared, verified)
    else:
        schedule_individual(root, state, policy, pending, active, shared, verified)


def schedule_joint(root, state, models, transport, pending, active, shared, verified):
    scene = state["scene"]
    order = sorted(pending)
    slots = scene["seats"] - len(active)
    if slots <= 0 or not pending:
        if state["order"] != order:
            state["order"] = order
            save(root, state, "queue_updated")
        return
    if (root / "pause.request").exists() or (root / "drain.json").exists():
        return
    fingerprint = digest([
        scene["capability_catalog"]["source"], order, active, sorted(shared), sorted(verified), slots,
    ])
    if state["ranking_input"] == fingerprint:
        return
    feasible, options = bundle_options(pending, active, shared, verified, slots)
    if not options:
        state.update(order=order, ranking_input=fingerprint)
        claims = parallel_claims(active, shared, verified)
        decisions = []
        for key in order:
            _, conflicts, _, exact, hold = parallel_conflicts(pending[key], shared, claims)
            decisions.append(dict(task=key, conflicts=sorted(conflicts),
                                  exact_edges=sorted(exact), hold=hold))
        save(root, state, "batch_waiting", open_seats=slots, shared=sorted(shared),
             decisions=decisions)
        return
    if len(options) == 1:
        chosen = options[0]
        source, reason = "only_option", "Only one nondominated compatible bundle."
    else:
        procedures = {
            key: {"instruction": pending[key]["task"], "sequence": pending[key]["sequence"]}
            for key in sorted({key for option in options for key in option["tasks"]})
        }
        brief = dict(
            vacant_seats=slots,
            published_families=sorted(shared),
            active=[dict(task=row["task"], instruction=row["instruction"],
                         unpublished_families=sorted(set(row["families"]) - shared)) for row in active],
            task_routes=procedures,
            options=options,
        )
        image = root / scene["board"] / "observations" / scene["id"] / "agentview.png"
        answer = ask(root, "supervisor", models, brief, image, template="select_bundle", transport=transport)
        chosen = next((option for option in options if option["option_id"] == answer.get("option_id")), None)
        reason = answer.get("reason")
        if chosen is None or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Supervisor must select a supplied bundle and explain the trade-off")
        source = "agent"
    if (root / "pause.request").exists() or (root / "drain.json").exists():
        return
    assignments = {key: add_reservation(state, key, pending[key]) for key in chosen["tasks"]}
    selection = dict(
        **chosen, source=source, reason=reason, feasible_bundles=feasible,
        pareto_bundles=len(options), assignments=assignments,
    )
    state.update(order=sorted(pending.keys() - assignments.keys()),
                 ranking_input=fingerprint, selection=selection)
    save(root, state, "batch_selected", selection=selection, shared=sorted(shared))


def schedule_individual(root, state, policy, pending, active, shared, verified):
    """Preserve the historical single-seat ranking experiment."""
    while True:
        ranking = rank(pending, policy["order"], active, shared, verified)
        order = [r["task"] for r in ranking]
        fingerprint = digest(
            [policy["source"], ranking, [j["task"] for j in active], sorted(shared)]
        )
        if state["ranking_input"] != fingerprint:
            state.update(order=order, ranking_input=fingerprint)
            save(
                root,
                state,
                "ranked",
                order=order,
                decisions=ranking,
                active=[j["task"] for j in active],
                shared=sorted(shared),
            )
        if len(active) >= state["scene"]["seats"] or not ranking or ranking[0]["hold"]:
            return
        if (root / "drain.json").is_file() or (root / "pause.request").exists():
            return
        key = order[0]
        row = pending.pop(key)
        reserve(root, state, key, row, ranking[0])
        active.append(
            {"task": key, "operators": row["operators"], "families": row["families"]}
        )
