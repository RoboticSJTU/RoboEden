"""Deterministic development-route coverage within one scene; not an L5 verdict."""


def action_key(edge):
    """Graph expressions are canonical signed conjunctions over scene-specific objects."""
    step = edge["step"]
    effect = edge["effect"]
    # State-neutral operations (e.g. two different observations) need a named match.
    return (tuple(sorted(step["object_ids"])), edge["precondition"], effect,
            step["instruction"] if effect == "(and)" else None)


def witness(short, long):
    """Return distinct, increasing one-based positions, or None. Do not join separate routes."""
    remaining = iter(enumerate(long, 1))
    positions = []
    for step in short:
        found = next((i for i, other in remaining if other == step), None)
        if found is None:
            return None
        positions.append(found)
    return positions or None


def covered_sequences(sequences, protected=()):
    """Keep maximal routes; ties prefer an existing assignment, then the stable task name."""
    kept, covered = [], {}
    protected = set(protected)
    for task in sorted(sequences, key=lambda k: (-len(sequences[k]), k not in protected, k)):
        if task not in protected:
            for parent in kept:
                positions = witness(sequences[task], sequences[parent])
                if positions is not None:
                    covered[task] = {"by": parent, "positions": positions}
                    break
        if task not in covered:
            kept.append(task)
    return covered
