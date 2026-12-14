"""Logical inclusion between partial regions defined by grounded literals.

Missing atoms remain unknown. With no additional domain axioms, a region is
contained in another exactly when it specifies all the other's literals.
"""


def region_subset(narrower, broader, strict=False):
    """Return whether the region of ``narrower`` is contained in ``broader``.

    Literal inclusion runs in the opposite direction to region inclusion.
    Inputs must be consistent conjunctions in the same grounded vocabulary.
    """
    narrower, broader = frozenset(narrower), frozenset(broader)
    return broader < narrower if strict else broader <= narrower


def build_subset_relations(regions, object_symbols, task_ids=None):
    """Return all strict inclusions, marking their transitive reduction.

    ``regions`` maps node IDs to literal sets. Equal formulas should already
    have been deduplicated. The returned relations are logical, not actions.
    """
    regions = {identifier: frozenset(state) for identifier, state in regions.items()}
    task_ids = task_ids or {}
    pairs = [(narrower, broader) for narrower in sorted(regions)
             for broader in sorted(regions)
             if region_subset(regions[narrower], regions[broader], strict=True)]
    ancestors = {identifier: set() for identifier in regions}
    for narrower, broader in pairs:
        ancestors[narrower].add(broader)

    def literal_text(literal):
        positive, predicate, arguments = literal
        atom = "(" + " ".join([predicate, *[object_symbols[arg] for arg in arguments]]) + ")"
        return atom if positive else f"(not {atom})"

    return [{"id": index, "narrower": narrower, "broader": broader,
             "extra_literals": [literal_text(term) for term in sorted(regions[narrower] - regions[broader])],
             "direct": not any(broader in ancestors[middle] for middle in ancestors[narrower]),
             "cross_task": any(left != right for left in task_ids.get(narrower, ())
                               for right in task_ids.get(broader, ()))}
            for index, (narrower, broader) in enumerate(pairs)]
