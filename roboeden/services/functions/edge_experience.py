"""Store versioned development experience for individual graph operators."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


IDENTITY_FIELDS = ("scene_id", "graph_version", "edge_id")


def _edge_key(edge):
    key = tuple(edge[name] for name in IDENTITY_FIELDS)
    if not all(isinstance(value, str) and value.strip() for value in key):
        raise ValueError("An edge requires nonempty scene, graph version, and operator identity")
    return key


def _read_evidence(root, reference):
    path = (root / reference["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Evidence must be packaged inside the experience registry")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != reference["sha256"]:
        raise ValueError(f"Evidence digest mismatch: {reference['file']}")
    return path


def register_edge(root, case):
    """Write an immutable case for one edge, with raw evidence and transfer notes."""
    root = Path(root).resolve()
    edge = case["edge"]
    identity = _edge_key(edge) + (case["run_id"],)
    if not all(edge.get(name) for name in ("source_node", "target_node", "skill", "mechanism")):
        raise ValueError("Expected the concrete source and target nodes and a skill profile")
    if not case["attempts"]:
        raise ValueError("Expected at least one observed attempt")
    for attempt in case["attempts"]:
        if not attempt["evidence"]:
            raise ValueError("Expected evidence for each attempt")
        for reference in attempt["evidence"]:
            _read_evidence(root, reference)
    cases = root / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    destination = cases / f"{key}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=cases, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(case, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def find_related(root, current_edge, *, limit=3):
    """Prefer matching skills, then the same mechanism and physical constraints."""
    root = Path(root).resolve()
    current = _edge_key(current_edge)
    scope = current_edge.get("operation_scope")
    requested = set(current_edge.get("constraints", []))
    by_edge = {}
    for path in sorted((root / "cases").glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        edge = case["edge"]
        if edge["skill"] != current_edge["skill"] or _edge_key(edge) == current:
            continue
        if scope is not None and edge.get("operation_scope") != scope:
            continue
        same_mechanism = edge["mechanism"] == current_edge["mechanism"]
        overlap = sorted(requested.intersection(edge.get("constraints", [])))
        rank = (int(same_mechanism), len(overlap), len(case.get("transfer_notes", [])),
                int(any(a["status"] == "accepted" for a in case["attempts"])))
        key = _edge_key(edge)
        if key not in by_edge or rank > by_edge[key][0]:
            by_edge[key] = (rank, path, overlap, case)
    candidates = sorted(by_edge.values(), key=lambda row: (*(-n for n in row[0]), row[1].name))
    return [
        dict(case=case, case_file=str(path.relative_to(root)),
             same_mechanism=bool(rank[0]), matched_constraints=overlap)
        for rank, path, overlap, case in candidates[:limit]
    ]


def all_cases(root, current_edge):
    """Read every published case and rank it without restricting retrieval."""
    root = Path(root).resolve()
    current = _edge_key(current_edge)
    requested = set(current_edge.get("constraints", []))
    results = []
    for path in sorted((root / "cases").glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        edge = case["edge"]
        identity = _edge_key(edge)
        relations = dict(same_edge=identity == current,
                         same_skill=edge["skill"] == current_edge["skill"],
                         same_mechanism=edge["mechanism"] == current_edge["mechanism"],
                         same_scope=bool(edge.get("operation_scope")) and
                         edge.get("operation_scope") == current_edge.get("operation_scope"),
                         matched_constraints=sorted(requested.intersection(edge.get("constraints", []))))
        results.append(dict(case=case, case_file=str(path.relative_to(root)), **relations))
    return sorted(results, key=lambda row: (-row["same_edge"], -row["same_skill"], -row["same_mechanism"],
                                            -row["same_scope"], -len(row["matched_constraints"]), row["case_file"]))


def experience_context(root, current_edge, *, mode="distilled", limit=3):
    """Prepare independently scoped control, raw-evidence, or distilled context."""
    if mode not in {"none", "raw", "distilled", "all"}:
        raise ValueError(f"Unknown experience mode: {mode}")
    if mode == "none":
        return []
    root = Path(root).resolve()
    context = []
    matches = all_cases(root, current_edge) if mode == "all" else find_related(root, current_edge, limit=limit)
    for match in matches:
        case = match.pop("case")
        references = [reference for attempt in case["attempts"] for reference in attempt["evidence"]]
        item = dict(match, edge=case["edge"])
        if mode == "distilled":
            for reference in references:
                _read_evidence(root, reference)
            item["transfer_notes"] = case.get("transfer_notes", [])
            item["evidence_ids"] = references
        else:
            item["attempts"] = case["attempts"]
            item["evidence"] = [dict(reference, path=str(_read_evidence(root, reference)))
                                for reference in references]
            if mode == "all":
                item["transfer_notes"] = case.get("transfer_notes", [])
                item["run_id"] = case["run_id"]
                if case.get("new_capability"):
                    item["new_capability"] = case["new_capability"]
        context.append(item)
    return context


def with_edge_experience(diagnose, root, current_edge, *, mode="distilled", limit=3):
    """Adapt an existing Stage 3 diagnosis callback without changing its contract."""
    def augmented(context):
        return diagnose(dict(context, related_edge_experience=experience_context(
            root, current_edge, mode=mode, limit=limit)))

    return augmented
