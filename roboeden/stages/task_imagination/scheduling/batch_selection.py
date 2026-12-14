"""Build compatible task bundles and expose the nondominated objectives."""

from itertools import combinations

from .seat_ranking import parallel_claims, parallel_conflicts

METHOD_WEIGHT = 0.5


def feasible_bundles(pending, active, shared, verified, slots):
    # Keep one valid reservation order per set. Future compatibility depends on its
    # membership, so other orders of the same prefix need not be retained.
    level = {(): ()}
    for _ in range(min(slots, len(pending))):
        next_level = {}
        for chosen, order in level.items():
            occupants = [*active, *(pending[name] for name in chosen)]
            claims = parallel_claims(occupants, shared, verified)
            for name in sorted(pending.keys() - set(chosen)):
                key = tuple(sorted((*chosen, name)))
                if key not in next_level and not parallel_conflicts(pending[name], shared, claims)[-1]:
                    next_level[key] = (*order, name)
        if not next_level:
            break
        level = next_level
    return list(level.values()) if () not in level else []


def overlap(left, right):
    def jaccard(a, b):
        return len(a & b) / len(a | b) if a or b else 0.0

    a = {family.split("/", 1)[0] for family in left}
    b = {family.split("/", 1)[0] for family in right}
    return (jaccard(left, right) + METHOD_WEIGHT * jaccard(a, b)) / (1 + METHOD_WEIGHT)


def bundle_options(pending, active, shared, verified, slots):
    bundles = feasible_bundles(pending, active, shared, verified, slots)
    families = {name: set(row["families"]) - shared for name, row in pending.items()}
    peers = [set(row["families"]) - shared for row in active]
    claims = set().union(*peers)
    rows = []
    for names in bundles:
        selected = [families[name] for name in names]
        available = set().union(*selected) - claims
        future = sorted(families.keys() - set(names))
        downstream = {}
        for family in sorted(available):
            tasks = [name for name in future if family in families[name]]
            if tasks:
                downstream[family] = tasks
        cost = sum(family not in shared for name in names for family in pending[name]["families"])
        redundancy = sum(overlap(a, b) for a, b in combinations(selected, 2))
        redundancy += sum(overlap(a, b) for a in selected for b in peers)
        rows.append(dict(
            tasks=names,
            gain=sum(map(len, downstream.values())),
            cost=cost,
            overlap=round(redundancy, 9),
            downstream=downstream,
        ))
    return len(bundles), pareto_frontier(rows)


def pareto_frontier(rows):
    if not rows:
        return []
    vectors = [(row["gain"], -row["cost"], -row["overlap"]) for row in rows]
    frontier = set()
    for vector in sorted(set(vectors), reverse=True):
        if not any(all(a >= b for a, b in zip(best, vector)) for best in frontier):
            frontier.add(vector)
    limits = [(min(axis), max(axis)) for axis in zip(*vectors)]
    options = []
    for row, vector in zip(rows, vectors):
        if vector not in frontier:
            continue
        values = [round((x - lo) / (hi - lo), 6) if hi > lo else 1.0
                  for x, (lo, hi) in zip(vector, limits)]
        normalized = dict(zip(("downstream_gain", "simplicity", "diversity"), values))
        options.append({**row, "option_id": f"p{len(options) + 1:03d}", "normalized": normalized})
    return options
