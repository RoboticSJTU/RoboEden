"""Review verified lead edits against unassigned routes before coverage and dispatch."""

from roboeden.services.mcps.local_sequence import server as local

from roboeden.stages.skill_learning.edge_io import read_json
from roboeden.stages.task_imagination.task_graph.routes import routes
from .store import save, scene_data, version


def step_key(step):
    return (sorted(step["object_ids"]), step["precondition"], step["effect"],
            step["instruction"] if step["effect"] == "(and)" else None)


def sites(sequence, old, start, count):
    """Match the source transition, or both neighboring anchors for an insertion."""
    keys = list(map(step_key, sequence))
    source = list(map(step_key, old))
    for i in range(len(keys) - count + 1):
        if count:
            if keys[i:i + count] == source[start:start + count]:
                yield i
        elif (keys[i-1:i] if i else []) == (source[start-1:start] if start else []) and (
            keys[i:i+1] == source[start:start+1]
        ):
            yield i


def collect(root, state, current, events, assigned):
    from .events import lane

    sc = state["scene"]
    selected = routes(current["graph"], sc["pinned"])
    tasks = {t["task_name"]: t for t in current["draft"]["tasks"]}
    targets = {}
    for name, row in selected.items():
        if name not in assigned:
            path = int(row["path"].split("-")[1]) - 1
            targets[name] = (row["task"], path, tasks[name]["paths"][path]["atomic_steps"])
    changes, options = [], {}
    for n, event in enumerate(events, 1):
        edit = event["change"]
        original = read_json(root / "versions" / sc["id"] / (event["parent"] + ".json"))
        task = next(t for t in original["draft"]["tasks"] if t["task_name"] == edit["task"])
        old = task["paths"][edit["path_index"]]["atomic_steps"]
        start, count = edit["start"], edit["count"]
        source = lane(root, state, state["jobs"][event["job"]]) / "supervisor-outbox" / event["source"]
        changes.append(dict(id=n, task=edit["task"], before=event["before"], after=event["after"],
                            observation=read_json(source)["observation"]))
        new = event["patch"]["steps"]
        for name, (_, path, seq) in targets.items():
            for i in sites(seq, old, start, count):
                if not count and (not new or seq[i:i+len(new)] == new):
                    continue
                options[str(len(options) + 1)] = dict(change=n, task=name, path=path, start=i,
                                                       count=count, steps=new)
    brief = dict(changes=changes, unstarted={
        k: dict(instruction=ins, actions=[s["instruction"] for s in seq])
        for k, (ins, _, seq) in targets.items()
    }, options={k: {f: opt[f] for f in ("change", "task", "start", "count")}
                for k, opt in options.items()})
    return brief, options


def selections(answer, brief, options):
    rows = answer["tasks"]
    if not isinstance(rows, dict) or rows.keys() != brief["unstarted"].keys():
        raise ValueError("Review every unstarted task exactly once")
    edits = []
    for name, row in rows.items():
        ids = row["apply"]
        if (not isinstance(row["reason"], str) or not row["reason"].strip()
                or not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)):
            raise ValueError("Expected option IDs and a decision reason")
        end = -1
        selected = [options[i] for i in ids]
        for opt in sorted(selected, key=lambda o: o["start"]):
            if opt["task"] != name or opt["start"] < end:
                raise ValueError("Wrong task or overlapping transfers")
            end = opt["start"] + max(1, opt["count"])
        edits.extend(sorted(selected, key=lambda o: -o["start"]))
    return edits


def review(root, state, assigned, models, transport):
    from .planning import ask

    sc = state["scene"]
    seen = set(sc.get("peer_reviewed_sources", []))
    events = [e for e in state["journal"] if e["event"] == "revised" and e["source"] not in seen]
    if not events:
        return
    sid = sc["id"]
    current = scene_data(root, state, sid)
    brief, options = collect(root, state, current, events, assigned)
    answer = {"tasks": {}}
    if brief["unstarted"]:
        image = root / sc["board"] / "observations" / sid / "agentview.png"
        answer = ask(root, "supervisor", models, brief, image, template="review_transfers",
                     transport=transport)
    edits = selections(answer, brief, options)
    draft = current["draft"]
    scope = read_json(root / "inputs" / sid / "scope.json")
    old = sc["version"]
    for opt in edits:
        task = next(t for t in draft["tasks"] if t["task_name"] == opt["task"])
        change = dict(task=opt["task"], path_index=opt["path"], start=opt["start"],
                      count=opt["count"], replacement=[s["instruction"] for s in opt["steps"]])
        draft, graph = local.apply(dict(scope, draft=draft, change=change), dict(
            steps=opt["steps"], required_initial_facts=task["required_initial_facts"], add_predicates=[]))
    if edits:
        sc["version"] = version(root, sid, draft, graph)
        state["ranking_input"] = None
    sources = [e["source"] for e in events]
    sc["peer_reviewed_sources"] = sorted(seen.union(sources))
    save(root, state, "peer_sequences_reviewed", parent=old, version=sc["version"], sources=sources,
         decisions=answer["tasks"], applied=edits)
