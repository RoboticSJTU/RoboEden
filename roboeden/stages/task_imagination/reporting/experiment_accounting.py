"""Export an experiment's timestamped provider counters without exposing raw session contents."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from roboeden.stages.skill_learning.edge_io import read_json, write_atomic


def samples(path):
    points = []
    with path.open("rb") as stream:
        for line in stream:
            if b'"token_count"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue  # A live final line may still be flushing.
            payload = record.get("payload", {})
            if payload.get("type") != "token_count":
                continue
            info = payload.get("info") or {}
            counts = info.get("total_token_usage")
            if not counts or not isinstance(counts.get("total_tokens"), int):
                continue
            if not points or points[-1]["cumulative"] != counts:
                points.append({"utc": record["timestamp"], "cumulative": counts})
    return points


def accounting(run, desktop_home):
    trace = read_json(run / "agent_trace/summary.json")
    now = datetime.now(timezone.utc)
    by_scope = {"desktop": {}, "isolated_codex": {}}
    threads = {}
    earliest, latest, open_turns = None, None, False
    for tid, agent in trace["agents"].items():
        observers = {Path(p).parts[0] for p in agent["transcripts"]}
        kinds = {trace["observers"][o]["source"]["kind"] for o in observers}
        if len(kinds) != 1:
            raise ValueError("Cannot uniquely attribute a thread to its source")
        kind = kinds.pop()
        home = desktop_home if kind == "desktop" else run / ".codex"
        files = list((home / "sessions").glob(f"*/*/*/rollout-*-{tid}.jsonl"))
        pts = samples(files[0]) if len(files) == 1 else []
        for turn in agent["turns"].values():
            start, end = turn.get("start_epoch"), turn.get("end_epoch")
            if start is not None:
                earliest = start if earliest is None else min(earliest, start)
            if end is None:
                open_turns = True
            else:
                latest = end if latest is None else max(latest, end)
        threads[tid] = {"source": kind, "model": agent["model"], "turns": agent["turns"],
                        "transcripts": agent["transcripts"], "usage_series": pts,
                        "usage_status": "observed" if pts else "unavailable"}
        if pts:
            for k, n in pts[-1]["cumulative"].items():
                if isinstance(n, int):
                    by_scope[kind][k] = by_scope[kind].get(k, 0) + n
    end = now.timestamp() if open_turns else latest
    return {"observed_at": now.isoformat(), "running_or_missing_turn_end": open_turns,
            "elapsed_wall_seconds": round(end - earliest, 3) if earliest and end else None,
            "source": "Provider cumulative counter per unique thread; cached input is a subset, not additive.",
            "known_usage_by_source": by_scope, "threads": threads,
            "observer_gaps": {k: o["gaps"] for k, o in trace["observers"].items() if o.get("gaps")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--desktop-home", type=Path, default=Path(os.getenv("CODEX_HOME", Path.home() / ".codex")))
    args = p.parse_args()
    write_atomic(args.run / "experiment-accounting.json", accounting(args.run, args.desktop_home))


if __name__ == "__main__":
    main()
