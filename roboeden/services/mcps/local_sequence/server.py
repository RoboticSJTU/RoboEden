"""Apply a bounded edit to a host-pinned draft and verify its entire derived graph."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.task_imagination.task_graph.routes import rebuild

SERVER = "local-sequence"
TOOL = "check_local_sequence"


def apply(scope, patch):
    if not isinstance(patch, dict) or set(patch) != {
        "steps",
        "required_initial_facts",
        "add_predicates",
    }:
        raise ValueError("Expected steps, required_initial_facts, add_predicates")
    change = scope["change"]
    steps = patch["steps"]
    if (
        not isinstance(steps, list)
        or [s["instruction"] for s in steps] != change["replacement"]
    ):
        raise ValueError("Replacement must match the observed language sequence")
    draft = deepcopy(scope["draft"])
    task = next(t for t in draft["tasks"] if t["task_name"] == change["task"])
    seq = task["paths"][change["path_index"]]["atomic_steps"]
    start, count = change["start"], change["count"]
    if not 0 <= start <= start + count <= len(seq):
        raise ValueError("Splice is outside assigned path")
    seq[start : start + count] = steps
    if not seq:
        raise ValueError("Cannot approve a task by deleting its entire path")
    task["required_initial_facts"] = patch["required_initial_facts"]
    added = patch["add_predicates"]
    if not isinstance(added, list) or any(
        not isinstance(p, str) or p in draft["predicates"] for p in added
    ):
        raise ValueError("Expected new declarations only")
    draft["predicates"].extend(added)
    graph = rebuild(draft, scope)
    return draft, graph


def check(scope, patch):
    draft, graph = apply(scope, patch)
    return {"ok": True, "draft_sha256": digest(draft), "graph_sha256": digest(graph)}


def create_server(scope, record):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP(SERVER)

    @server.tool(structured_output=False)
    def check_local_sequence(patch: dict) -> str:
        """Splice and rebuild this pinned graph. Return the successful receipt unchanged."""
        try:
            receipt = check(scope, patch)
        except (ValueError, TypeError, KeyError, IndexError) as error:
            receipt = {"ok": False, "error": str(error)}
        record({"patch": patch, **receipt})
        return json.dumps(receipt)

    return server


def materialize(scope, ack, checks):
    if not checks or not checks[-1]["ok"]:
        raise ValueError("Missing successful local revision check")
    patch = checks[-1]["patch"]
    if ack != check(scope, patch):
        raise ValueError("Local revision receipt mismatch")
    return patch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("inventory", "checks"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()

    def record(row):
        with args.checks.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    create_server(json.loads(args.inventory.read_bytes()), record).run(
        transport="stdio"
    )
