"""Read and publish immutable campaign graph and route revisions."""

from fcntl import LOCK_EX, flock

from roboeden.stages.skill_learning.edge_io import read_json, write_atomic


def design_version(board):
    pointer = board / "current-design.json"
    return read_json(pointer)["version"] if pointer.is_file() else read_json(board / "campaign.json")["graph_version"]


def design_snapshot(board):
    pointer = board / "current-design.json"
    if pointer.is_file():
        return read_json(board / "design-revisions" / read_json(pointer)["version"] / "design.json")
    config = read_json(board / "campaign.json")
    graph, = read_json(board / "state_graphs.json")
    return dict(version=config["graph_version"], ancestors=[], graph=graph,
                candidates=read_json(board / "candidates.json"), classes=read_json(board / "action-classes.json"))


def design_records(board, key, filename):
    if (board / "current-design.json").is_file():
        return design_snapshot(board)[key]
    return read_json(board / filename)


def shared_operator_id(value):
    """Return the graph ID for an operator with a shared numeric identity."""
    key = str(value).removeprefix("E")
    return int(key) if key.isdecimal() else None


def blocked_operators(assignments, completed=()):
    recorded = [*assignments.get("blocked_edges", {}).values(), *assignments.get("earlier_blocked_edges", ())]
    canonical = map(shared_operator_id, recorded)
    return {edge for edge in canonical if edge is not None} - set(completed)


def publish_design(board, design):
    version = design["version"]
    path = board / "design-revisions" / version / "design.json"
    with (board / "design.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        current = design_version(board)
        if current == version:
            if read_json(path) != design:
                raise ValueError("A published graph version was changed")
            return
        if current != design["parent"]:
            raise ValueError("The campaign graph changed during redesign")
        if path.is_file():
            if read_json(path) != design:
                raise ValueError("A graph revision ID was reused")
        else:
            write_atomic(path, design)
        write_atomic(board / "current-design.json", {"version": version})
