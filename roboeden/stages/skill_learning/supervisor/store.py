"""Single-writer supervisor journal; immutable scene versions are published before pointers."""

import os
from pathlib import Path
import re
from uuid import uuid4

from roboeden.stages.task_imagination.proposal.sequence_contract import compile_draft
from roboeden.stages.task_imagination.infra.artifacts import digest
from roboeden.stages.task_imagination.infra.transcript import utc_now
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from roboeden.stages.task_imagination.task_graph.routes import routes

ROOT = Path(__file__).resolve().parents[4]
SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def save(root, state, kind, **details):
    state["journal"].append(dict(time=utc_now(), event=kind, **details))
    write_atomic(root / "state.json", state)


def version(root, sid, draft, graph):
    key = digest(draft)
    path = root / "versions" / sid / (key + ".json")
    if not path.exists():
        write_atomic(path, dict(draft=draft, graph=graph))
    return key


def scene_data(root, state, sid):
    if sid != state["scene"]["id"]:
        raise ValueError("Different scene; start a new supervisor")
    return read_json(root / "versions" / sid / (state["scene"]["version"] + ".json"))


def init(root, board, seats=None, simulation=False):
    root = root.resolve()
    if not isinstance(board, Path) or (seats is not None and not 1 <= seats <= 3):
        raise ValueError("Supply exactly one scene board and one to three seats")
    root.mkdir(parents=True, exist_ok=False)
    if not simulation:
        from roboeden.stages.skill_learning.practice.runtime_pin import freeze
        freeze(root, ROOT / "runtime/libraries")
    state = dict(
        id=uuid4().hex[:12],
        simulation=simulation,
        jobs={},
        journal=[],
        order=[],
        ranking_input=None,
    )
    board = board.resolve(strict=True)
    conf = read_json(board / "campaign.json")
    sid = conf["scene_id"]
    if not SLUG.fullmatch(sid):
        raise ValueError("Invalid scene")
    if (
        any(read_json(board / "assignments.json").values())
        or (board / "services.json").exists()
    ):
        raise ValueError(
            "Import only an unstarted board; never adopt a live legacy campaign"
        )
    (graph,) = read_json(board / "state_graphs.json")
    if graph["scene_id"] != sid:
        raise ValueError("Board graph scene mismatch")
    folder = board / "joint_generation" / sid
    scope = read_json(folder / "prompt.json")["sequence_check"]
    source = read_json(folder / "response.json")
    draft = source["sequence_checks"][-1]["draft"]
    if compile_draft(draft, scope) != source["result"]:
        raise ValueError("Archived Sequence receipt differs from supplied draft")
    (catalog,) = read_json(board / "tasks.json")
    tasks = {t["name"]: t for t in catalog["tasks"]}
    scene = {
        **catalog,
        "tasks": [
            tasks.get(t["name"], {"name": t["name"], "instruction": t["instruction"]})
            for t in graph["tasks"]
        ],
    }
    from roboeden.stages.task_imagination.task_graph.routes import rebuild

    if routes(rebuild(draft, {"inventory": scope, "scene": scene})) != routes(graph):
        raise ValueError("Board routes do not match the archived Sequence")
    selected = board / "development-draft.json"
    if selected.is_file():
        # The original Sequence receipt remains immutable. Edits and edge monitoring
        # start from the checked, projected minimum-tree routes, not the old graph.
        draft = read_json(selected)
        graph = rebuild(draft, {"inventory":scope,"scene":scene})
    state["scene"] = dict(
        id=sid,
        board=os.path.relpath(board, root),
        seats=seats or conf["max_active_tasks"],
        version=version(root, sid, draft, graph),
        verified={},
        accepted=[],
        pinned={},
    )
    write_atomic(
        root / "inputs" / sid / "scope.json", dict(inventory=scope, scene=scene)
    )
    from .limits import CONFIG, settings
    (root / CONFIG.name).write_bytes(CONFIG.read_bytes())
    settings(root)
    write_atomic(root / "recovery-policy.json", {"stall_seconds": 300})
    save(root, state, "initialized")
