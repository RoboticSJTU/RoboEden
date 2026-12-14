"""Merge native planner-session usage with receipt fallback without counting a turn twice."""

from bisect import bisect_right
from collections import defaultdict

from roboeden.stages.task_imagination.reporting.usage import SESSION_NAME, usage_log


def include_planner_sessions(run, starts, attempts):
    # Supervised planner outputs (including L5) have one dedicated, run-local home per run.
    scopes = sorted(starts)
    times = [s[0] for s in scopes]
    logged = defaultdict(list)
    seen = set()
    for path in (run / "planner-runs").glob(
        "*/codex-home/sessions/*/*/*/rollout-*.jsonl"
    ):
        match = SESSION_NAME.fullmatch(path.name)
        if not match or match[1] in seen or path.resolve() != path.absolute():
            continue
        seen.add(match[1])
        for stamp, _, delta in usage_log(path, "development")[0]:
            i = bisect_right(times, stamp) - 1
            key = scopes[i][1] if i >= 0 else "[null, null]"
            logged[key].append((stamp, delta))
    for key, events in logged.items():
        receipts = [a for a in attempts if a["edge"] == key and a["tokens"] is not None]
        if sum(n for _, n in events) < sum(a["tokens"] for a in receipts):
            continue
        for a in receipts:
            a["tokens"] = None
        attempts.extend(
            dict(edge=key, recorded=t, tokens=n, development_tokens=None, context=None)
            for t, n in events
        )
