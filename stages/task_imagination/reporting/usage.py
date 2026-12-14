"""Measure logged model usage and attribute isolated development calls to edge scopes."""

from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import re


SESSION_NAME = re.compile(r"rollout-.*-([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\.jsonl$")
CONTEXT_NAME = re.compile(r"(.+)-(\d{19})\.json$")


def model_total(usage):
    total = usage.get("total_tokens")
    if type(total) is int and total >= 0:
        return total
    incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    if type(incoming) is int and type(outgoing) is int and min(incoming, outgoing) >= 0:
        return incoming + outgoing
    return None


def planner_tokens(attempt):
    usage = attempt.get("token_usage") or {}
    for key in ("planner_total_tokens", "product_planner_tokens", "planner_tokens", "product_planner"):
        value = usage.get(key)
        if type(value) is int and value >= 0:
            return value
        if isinstance(value, dict) and model_total(value) is not None:
            return model_total(value)
    return model_total(dict(input_tokens=usage.get("planner_input_tokens"),
                            output_tokens=usage.get("planner_output_tokens")))


def reported_development_tokens(attempt):
    usage = attempt.get("token_usage") or {}
    development = usage.get("development_tokens", usage)
    return model_total(development) if isinstance(development, dict) else None


@lru_cache(maxsize=128)
def read_usage_log(path, modified_ns, size, kind):
    calls, previous, turn_start, task_usage = [], 0, None, []
    with path.open("rb") as stream:
        for line in stream:
            if kind == "coordinator":
                if b'"turn.completed"' not in line:
                    continue
            elif not any(event in line for event in (b'"token_count"', b'"task_started"', b'"task_complete"')):
                continue
            try:
                record = json.loads(line)
            except (UnicodeError, ValueError):
                continue
            if kind == "coordinator":
                if record.get("type") == "turn.completed":
                    total = model_total(record.get("usage") or {})
                    if total is not None:
                        timestamp = record.get("timestamp")
                        try:
                            timestamp = datetime.fromisoformat(timestamp).timestamp()
                        except (TypeError, ValueError):
                            timestamp = modified_ns / 1e9
                        task_usage.append((timestamp, total))
                continue
            if record.get("type") != "event_msg":
                continue
            payload = record.get("payload") or {}
            event = payload.get("type")
            if event not in {"task_started", "task_complete", "token_count"}:
                continue
            try:
                timestamp = datetime.fromisoformat(record["timestamp"]).timestamp()
            except (KeyError, TypeError, ValueError):
                continue
            if event == "task_started":
                turn_start = timestamp
            elif event == "task_complete":
                turn_start = None
            else:
                info = payload.get("info") or {}
                total = model_total(info.get("total_token_usage") or {})
                if total is None:
                    continue
                # Repeated snapshots are zero. Some older sessions reset their counters on resume.
                increment = total - previous if total >= previous else total
                previous = total
                calls.append((timestamp, turn_start, increment))
    return tuple(calls), tuple(task_usage)


def usage_log(path, kind):
    try:
        status = path.stat()
        return read_usage_log(path, status.st_mtime_ns, status.st_size, kind)
    except OSError:
        return (), ()


def edge_boundaries(run, attempts):
    # The dispatcher prepares the first packet before the isolated lead starts.
    first = None
    try:
        first = json.loads((run / "first-edge-context.json").read_text()).get("path")
    except (OSError, ValueError):
        pass
    referenced = defaultdict(set)
    for attempt in attempts:
        if attempt["context"]:
            context = Path(attempt["context"])
            if context.is_absolute():
                if not context.is_relative_to(run):
                    continue
                context = context.relative_to(run)
            referenced[str(context)].add(attempt["edge"])
    scopes = []
    for path in (run / "edge-context").glob("*.json"):
        match = CONTEXT_NAME.fullmatch(path.name)
        relative = str(path.relative_to(run))
        if match and relative != first:
            edge, timestamp = match.groups()
            linked = referenced[relative]
            if len(linked) == 1:
                edge, = linked
            scopes.append((int(timestamp) / 1e9, edge, path))
    return sorted(scopes)


@lru_cache(maxsize=512)
def context_classes(path, modified_ns, size):
    document = json.loads(path.read_text(encoding="utf-8"))
    return document.get("edge", {}), tuple(
        (case.get("edge", {}), case.get("same_edge", False)) for case in document.get("cases", ()))


def edge_category(metadata, categories, named):
    for identifier in (metadata.get("canonical_id"), metadata.get("edge_id")):
        key = str(identifier).removeprefix("E")
        if key in categories:
            return categories[key]
    skill = metadata.get("skill")
    return skill if skill in named else None


def starting_experience(path, edge, categories, named):
    try:
        details = path.stat()
        subject, cases = context_classes(path, details.st_mtime_ns, details.st_size)
    except (OSError, ValueError, TypeError):
        return None, None
    # A reference packet for an earlier operator cannot classify a different alternate.
    if subject.get("edge_id") != edge:
        subject = {"edge_id": edge}
    category = edge_category(subject, categories, named)
    if category is None:
        return None, None
    subject_key = str(subject.get("canonical_id", edge)).removeprefix("E")
    seen = set()
    for case, same_edge in cases:
        identifier = case.get("canonical_id", case.get("edge_id"))
        key = str(identifier).removeprefix("E")
        if (identifier is not None and not same_edge and key != subject_key
                and edge_category(case, categories, named) == category):
            seen.add((case.get("scene_id"), case.get("graph_version"), key))
    return category, len(seen)


def development_curve(starts, token_events, *, milestones=None):
    """Close each bucket at the last recorded usage before the next new edge."""
    points = [{"x": 0, "y": 0}]
    events = [(stamp, 0, count) for stamp, count in (milestones if milestones is not None else ((t, 1) for t in starts))]
    events.extend((stamp, 1, count) for stamp, count in token_events)
    for _, kind, count in sorted(events):
        if kind == 0:
            points.append({"x": points[-1]["x"] + count, "y": points[-1]["y"]})
        else:
            points[-1]["y"] += count
    return points


def task_usage(run, bootstrap, edges, attempts, observed, categories=None, *, scopes=None, milestones=None, persistent_scopes=False, recovery_logs=()):
    categories = categories or {}
    named = set(categories.values())
    scopes = edge_boundaries(run, attempts) if scopes is None else scopes
    edges = dict.fromkeys([*edges, *(edge for _, edge, _ in scopes)])
    observations, direct, planner, known_planner = defaultdict(int), defaultdict(int), defaultdict(int), set()
    for attempt in attempts:
        edge = attempt["edge"]
        edges.setdefault(edge)
        observations[edge] += 1
        if attempt["tokens"] is not None:
            planner[edge] += attempt["tokens"]
            known_planner.add(edge)
        if attempt["development_tokens"] is not None:
            direct[edge] += attempt["development_tokens"]

    timestamps = [start for start, _, _ in scopes]
    allocated = defaultdict(int)
    lead_events = []
    session_files = {}
    for path in sorted((run / ".codex/sessions").glob("*/*/*/rollout-*.jsonl")):
        if match := SESSION_NAME.fullmatch(path.name):
            session_files[match[1]] = path
    active_samples = 0
    lead_total = 0
    for path in session_files.values():
        calls, _ = usage_log(path, "development")
        active_samples += len(calls)
        for timestamp, turn_start, increment in calls:
            lead_total += increment
            if increment:
                lead_events.append((timestamp, increment))
            index = bisect_right(timestamps, timestamp) - 1
            if increment and index >= 0 and (persistent_scopes or turn_start is not None and timestamps[index] >= turn_start):
                allocated[scopes[index][1]] += increment

    coordinator_usage = []
    launch_logs = {p for p in bootstrap.glob(f"{run.name}*.jsonl")
                   if p.stem == run.name or p.stem.startswith(run.name + "-")}
    for path in launch_logs.union(recovery_logs):
        coordinator_usage.extend(usage_log(path, "coordinator")[1])
    lead_known = active_samples > 0
    development = allocated if lead_known else direct
    total_known = lead_known or bool(direct) or bool(coordinator_usage) or bool(known_planner)
    lead = lead_total if lead_known else sum(direct.values()) if direct else None
    coordinator = sum(value for _, value in coordinator_usage) if coordinator_usage else None
    product = sum(planner.values()) if known_planner else None
    total = sum(value for value in (lead, coordinator, product) if value is not None) if total_known else None
    first_context = {}
    for start, edge, path in scopes:
        first_context.setdefault(edge, (start, path))
    first_attempt = {}
    for attempt in attempts:
        if "recorded" in attempt:
            edge = attempt["edge"]
            first_attempt[edge] = min(attempt["recorded"], first_attempt.get(edge, attempt["recorded"]))
    developed = set(observations) | set(development)
    starts = [
        first_context[edge][0] if edge in first_context else first_attempt[edge]
        for edge in developed if edge in first_context or edge in first_attempt
    ]
    planner_events = [(attempt["recorded"], attempt["tokens"]) for attempt in attempts
                      if "recorded" in attempt and attempt["tokens"] is not None]
    if not lead_known:
        lead_events = [(attempt["recorded"], attempt["development_tokens"]) for attempt in attempts
                       if "recorded" in attempt and attempt["development_tokens"] is not None]
    curve = development_curve(starts, [*lead_events, *coordinator_usage, *planner_events]) if total_known else []
    rows = []
    for edge in edges:
        lead_edge = development.get(edge)
        model_edge = planner[edge] if edge in known_planner else None
        subtotal = sum(value for value in (lead_edge, model_edge) if value is not None)
        category, experience = starting_experience(first_context[edge][1], edge, categories, named) if (
            subtotal and edge in first_context and categories) else (None, None)
        rows.append(dict(edge=edge, accepted=edge in observed, attempts=observations[edge],
                         lead=lead_edge, planner=model_edge,
                         total=subtotal if lead_edge is not None or model_edge is not None else None,
                         method="trace" if lead_edge is not None and lead_known else
                         "receipt" if lead_edge is not None else None,
                         attempt_reported=direct.get(edge), category=category, experience=experience))
    curves = {key: development_curve([], [*lead_events, *coordinator_usage, *planner_events], milestones=steps)
              if total_known else [] for key, steps in (milestones or {}).items()}
    return dict(**({"curves": curves} if milestones is not None else {}),
                total=total, lead=lead, coordinator=coordinator, planner=product,
                unallocated=total - sum(row["total"] or 0 for row in rows) if total is not None else None,
                lead_from_trace=lead_known, planner_attempts=sum(a["tokens"] is not None for a in attempts),
                edges=rows, curve=curve)
