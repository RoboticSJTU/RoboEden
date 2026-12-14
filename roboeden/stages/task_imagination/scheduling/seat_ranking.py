"""Deterministic marginal seat choices from scene-scoped, model-labelled routes."""

import re
from collections import Counter

from roboeden.stages.task_imagination.infra.artifacts import digest

LABEL = re.compile(r"[a-z][a-z0-9_]{0,59}/[a-z][a-z0-9_]{0,59}\Z")


def step_keys(row):
    return [
        digest([action, objects])
        for action, objects in zip(row["sequence"], row["objects"], strict=True)
    ]


def catalog_input(rows, known):
    steps, candidates = {}, []
    for name, row in sorted(rows.items()):
        ids = []
        for key, action, objects in zip(
            step_keys(row), row["sequence"], row["objects"], strict=True
        ):
            if key not in steps:
                steps[key] = {
                    "id": str(len(steps)),
                    "action": action,
                    "objects": objects,
                }
            ids.append(steps[key]["id"])
        candidates.append({"id": name, "task": row["task"], "steps": ids})
    brief = {
        "candidates": candidates,
        "steps": [
            {**v, **({"family": known[k]} if k in known else {})}
            for k, v in steps.items()
        ],
    }
    return brief, {v["id"]: k for k, v in steps.items() if k not in known}


def checked_catalog(answer, names, missing, known):
    order = answer.get("order")
    if (
        not isinstance(order, list)
        or not all(isinstance(n, str) for n in order)
        or sorted(order) != sorted(names)
    ):
        raise ValueError("Supervisor must rank each scene candidate exactly once")
    return {"order": order, "labels": checked_families(answer, missing, known)}


def checked_families(answer, missing, known):
    families = answer.get("families")
    if (
        not isinstance(families, dict)
        or families.keys() != missing.keys()
        or not all(isinstance(v, str) and LABEL.fullmatch(v) for v in families.values())
    ):
        raise ValueError("Supervisor must label exactly the new action steps")
    return {**known, **{missing[k]: v for k, v in families.items()}}


def parallel_claims(active, shared, verified):
    occupied = {op for j in active for op in j["operators"]} - verified
    claimed = {f for j in active for f in j["families"]} - shared
    method_claims = [
        {f.split("/")[0] for f in set(job["families"]) - shared} for job in active
    ]
    return occupied, claimed, method_claims


def parallel_conflicts(row, shared, claims):
    occupied, claimed, method_claims = claims
    new = set(row["families"]) - shared
    conflict = new & claimed
    needed_methods = {f.split("/")[0] for f in new}
    exact = set(row["operators"]) & occupied
    frontier = next((f for f in row["families"] if f in new), None)
    hold = (
        "exact_edge"
        if exact
        else "capability"
        if conflict and (frontier in conflict or 2 * len(conflict) >= len(new))
        else "method_chain"
        if len(needed_methods) >= 2 and any(needed_methods <= c for c in method_claims)
        else None
    )
    return new, conflict, needed_methods, exact, hold


def rank(rows, prior, active, shared, verified):
    """Block exact unverified edges and high contention. Break soft ties by marginal utility."""
    claims = parallel_claims(active, shared, verified)
    methods = set().union(*claims[2])
    demand = Counter(f for r in rows.values() for f in set(r["families"]) - shared)
    positions = {n: i for i, n in enumerate(prior)}
    results = []
    for name, row in rows.items():
        families = set(row["families"])
        new, conflict, needed_methods, exact, hold = parallel_conflicts(row, shared, claims)
        related = needed_methods & methods
        reuse = len(families & shared) / len(families)
        unlock = sum((demand[f] - 1) for f in new) / (
            max(1, len(new)) * max(1, len(rows) - 1)
        )
        cold = 1 - positions[name] / max(1, len(prior) - 1)
        overlap = len(conflict) / max(1, len(new))
        score = 3 * reuse + cold + 0.25 * unlock - 2 * overlap
        results.append(
            {
                "task": name,
                "score": round(score, 6),
                "hold": hold,
                "shared": sorted(families & shared),
                "conflicts": sorted(conflict),
                "related_methods": sorted(related),
                "method_overlap": len(related) / max(1, len(needed_methods)),
                "exact_edges": sorted(exact),
                "new": sorted(new),
                "cold_rank": positions[name] + 1,
                "unlock": round(unlock, 6),
            }
        )
    return sorted(
        results,
        key=lambda v: (
            bool(v["hold"]),
            bool(v["conflicts"]),
            v["method_overlap"],
            -v["score"],
            v["cold_rank"],
            v["task"],
        ),
    )
