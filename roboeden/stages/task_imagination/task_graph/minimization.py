"""Unit-cost directed Steiner tree on the merged state graph, with goal witnesses."""

from collections import defaultdict, deque
from copy import deepcopy


def minimum(vertices, arcs, start, goals, seconds=90):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    targets = set(goals) - {start}
    if not targets:
        return [], {start: None}
    vi = {v: i for i, v in enumerate(vertices)}
    n = len(arcs)
    k = len(targets)
    if not n:
        raise ValueError("No path to a required goal")
    a = lil_matrix((len(vi) + n, 2 * n))
    b = np.zeros(len(vi))
    b[vi[start]] = k
    for v in targets:
        b[vi[v]] = -1
    for i, e in enumerate(arcs):
        a[vi[e["source"]], n + i] += 1
        a[vi[e["target"]], n + i] -= 1
        a[len(vi) + i, i] = -k
        a[len(vi) + i, n + i] = 1
    res = milp(
        c=np.r_[np.ones(n), np.zeros(n)],
        integrality=np.r_[np.ones(n), np.zeros(n)],
        bounds=Bounds(np.zeros(2 * n), np.r_[np.ones(n), np.full(n, k)]),
        constraints=LinearConstraint(
            a.tocsr(), np.r_[b, np.full(n, -np.inf)], np.r_[b, np.zeros(n)]
        ),
        options={"time_limit": seconds, "mip_rel_gap": 0.0},
    )
    if not res.success or abs(res.fun - res.mip_dual_bound) > 1e-6:
        raise ValueError("No certified minimum: " + res.message)
    chosen = [e for e, x in zip(arcs, res.x[:n]) if x > 0.5]
    outgoing = defaultdict(list)
    for e in chosen:
        outgoing[e["source"]].append(e)
    pred = {start: None}
    q = deque([start])
    while q:
        for e in outgoing[q.popleft()]:
            if e["target"] not in pred:
                pred[e["target"]] = e
                q.append(e["target"])
    if not targets <= pred.keys() or len(chosen) != len(pred) - 1:
        raise ValueError("Invalid tree certificate")
    return chosen, pred


def reduce_graph(graph):
    from .original import original_routes

    merged = graph["merged_graph"]
    nodes = merged["nodes"]
    (root,) = [n["id"] for n in nodes if n["initial"]]
    lookup = {v: n["id"] for n in nodes for v in n["original_node_ids"]}
    goals = {
        r["task"]: lookup[r["terminal"]]
        for r in original_routes(graph)["task_terminals"]
    }
    arcs = [
        dict(
            id="A" + str(e["id"]),
            source=e["source"],
            target=e["target"],
            raw=e["edge_ids"][0],
            kind="action",
        )
        for e in merged["edge_groups"]
    ]
    arcs += [
        dict(
            id="I" + str(e["id"]),
            source=e["narrower"],
            target=e["broader"],
            kind="implication",
        )
        for e in merged["subset_relations"]
    ]
    chosen, pred = minimum([n["id"] for n in nodes], arcs, root, goals.values())
    witnesses = {}
    for name, v in goals.items():
        route = []
        while v != root:
            e = pred[v]
            route.append(e["id"])
            v = e["source"]
        witnesses[name] = route[::-1]
    return dict(
        status="optimal",
        root=root,
        goals=goals,
        before=len(arcs),
        after=len(chosen),
        arcs=chosen,
        witnesses=witnesses,
    )


def project(graph, draft, scope, scene):
    """Compile the minimized routes into a separate editable development draft."""
    from roboeden.stages.task_imagination.task_graph.routes import rebuild
    from roboeden.stages.task_imagination.proposal.sequence_contract import compile_draft
    from roboeden.stages.task_imagination.task_graph.predicates import literals

    receipt = reduce_graph(graph)
    arcs = {e["id"]: e for e in receipt["arcs"]}
    raw = {e["id"]: e for e in graph["edges"]}
    tasks = {t["id"]: t["name"] for t in graph["tasks"]}
    templates = {t["task_name"]: t for t in draft["tasks"]}
    derived = deepcopy(draft)
    for t in derived["tasks"]:
        if t["task_name"] not in receipt["witnesses"]:
            continue
        steps = []
        for a in receipt["witnesses"][t["task_name"]]:
            if arcs[a]["kind"] == "implication":
                continue
            e = raw[arcs[a]["raw"]]
            orig = templates[tasks[e["task_id"]]]["paths"][
                int(e["path_id"].split("-")[1]) - 1
            ]["atomic_steps"][e["step"]["index"] - 1]
            steps.append(deepcopy(orig))
        # Selected routes can use initial facts from multiple original tasks.
        t.update(
            required_initial_facts=draft["initial_state"],
            paths=[{"atomic_steps": steps}],
        )
    compiled = compile_draft(derived, scope)
    symbols = {o["pddl_name"]: o["pddl_name"] for o in compiled["objects"]}
    ns = {n["id"]: n["verification_state"] for n in graph["merged_graph"]["nodes"]}
    for t in compiled["tasks"]:
        if t["task_name"] not in receipt["goals"]:
            continue
        steps = t["paths"][0]["atomic_steps"]
        final = steps[-1]["state_after"] if steps else compiled["initial_state"]
        if not literals(ns[receipt["goals"][t["task_name"]]], symbols) <= literals(
            final, symbols
        ):
            raise ValueError("Compiled witness lost its goal: " + t["task_name"])
    development = rebuild(derived, {"inventory": scope, "scene": scene})
    return receipt, derived, development
