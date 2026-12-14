"""Resolve exact language descriptions within ONE versioned assignment, never a graph ID."""


def locate(sequence, action):
    if isinstance(action, str):
        name = action
        occurrence = None
    elif isinstance(action, dict) and set(action) == {"name", "occurrence"}:
        name = action["name"]
        occurrence = action["occurrence"]
        if type(occurrence) != int or occurrence < 1:
            raise ValueError("Use a positive occurrence")
    else:
        raise ValueError("Use an action name; qualify repeated names with occurrence")
    indices = [i for i, v in enumerate(sequence) if v == name]
    if (
        not indices
        or (occurrence is None and len(indices) != 1)
        or (occurrence or 1) > len(indices)
    ):
        raise ValueError(f"Unknown or ambiguous action: {action!r}")
    return indices[(occurrence or 1) - 1]


def reference(sequence, index):
    name = sequence[index]
    return (
        name
        if sequence.count(name) == 1
        else dict(name=name, occurrence=sequence[: index + 1].count(name))
    )


def splice(sequence, event):
    op, before, after = (event[k] for k in ("operation", "before", "after"))
    if (
        not isinstance(before, list)
        or not isinstance(after, list)
        or not all(isinstance(s, str) and s.strip() for s in after)
    ):
        raise ValueError("Supply before references and exact after descriptions")
    if op == "insert" and not before and after:
        anchor = event["anchor"]
        if (
            not isinstance(anchor, dict)
            or len(anchor) != 1
            or not set(anchor) <= {"before", "after"}
        ):
            raise ValueError("Anchor an insertion before or after a named action")
        side, action = next(iter(anchor.items()))
        start = locate(sequence, action) + (side == "after")
    elif (op == "delete" and before and not after) or (
        op == "replace" and before and after
    ):
        positions = [locate(sequence, a) for a in before]
        start = positions[0]
        if positions != list(range(start, start + len(before))):
            raise ValueError("Report one contiguous change per acknowledged edit")
    else:
        raise ValueError("Operation and before/after disagree")
    new = sequence[:start] + after + sequence[start + len(before) :]
    if not new or new == sequence:
        raise ValueError("Empty or unchanged route")
    current = event["working_on"]
    if current is None:
        if event.get("phase") != "awaiting_replay":
            raise ValueError("Name the new current action or explicitly await replay")
    else:
        locate(new, current)
    return start, len(before), new
