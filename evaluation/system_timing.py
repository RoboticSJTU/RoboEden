"""End-to-end Stage 4 wall clock outside simulator trajectory ownership."""

import json
import time
import math
from datetime import datetime
from pathlib import Path

from .planner_timing import RECORD, retry_windows, turn_retry_windows

KEY = "system_thinking"
FILE = KEY + ".json"


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def stamp(path):
    try:
        return path.stat().st_mtime_ns / 1e9
    except FileNotFoundError:
        return None


def union_seconds(spans, start, end):
    cursor, total = start, 0.0
    for a, b in sorted(spans):
        left, right = max(cursor, start, a), min(end, b)
        if right > left:
            total += right - left
            cursor = right
    return total


def merged(spans):
    result = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def capped_slow_exclusions(slow, other, start, end, cap):
    """Keep the first eligible seconds per slow request, never credit a retry twice."""
    blocked = merged(other)
    tail = []
    for a, b in slow:
        cur, stop, left = max(start, a), min(b, end), cap
        for x, y in blocked + [(stop, stop)]:
            if y <= cur and x < stop:
                continue
            gap = max(0, min(stop, x) - cur)
            keep = min(gap, left)
            left -= keep
            if gap > keep:
                tail.append((cur + keep, cur + gap))
            cur = max(cur, y)
            if cur >= stop:
                break
    return tail


def budget_boundary(start, end, excluded, budget):
    """First wall instant when charged time reaches budget on a settled timeline."""
    cursor, left = start, budget
    for a, b in merged(excluded) + [(end, end)]:
        gap = max(0, min(a, end) - cursor)
        if left <= gap:
            return cursor + left
        left -= gap
        cursor = max(cursor, b)
    return end


def online_compaction_spans(task, end):
    """Only new Online hosts emit these lifecycle receipts; old runs stay unchanged."""
    active, spans = {}, []
    try:
        with (task / "online_compactions.jsonl").open() as f:
            for line in f:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                k = tuple(row["key"])
                if row["kind"] == "start":
                    active.setdefault(k, row["wall"])
                elif row["kind"] == "end" and k in active:
                    spans.append((active.pop(k), row["wall"]))
    except FileNotFoundError:
        pass
    return spans + [(s, end) for s in active.values()]


def slow_first_output_spans(task, end):
    """Online-only send-to-first-visible receipts, including the current open wait."""
    path = task / "online_first_output_waits.jsonl"
    spans = {}
    try:
        with path.open() as f:
            for line in f:
                if line.endswith("\n"):
                    row = json.loads(line)
                    a = row["start"]
                    if row["kind"] == "start":
                        spans[a] = (end, row["threshold"])
                    elif row["kind"] == "end" and a in spans:
                        spans[a] = (min(end, row["wall"]), spans[a][1])
    except FileNotFoundError:
        pass
    return [(a, b) for a, (b, threshold) in spans.items() if b - a > threshold]


def retries(root):
    task, repair = root / "task", root / "repair"
    windows = retry_windows(task)
    for item in read(task / RECORD).get("entries", {}).values():
        if item.get("source") == "operator_first_output" and (root / "operator_first_output.json").is_file():
            continue  # Live compatibility entry for workers started before this field existed.
        windows.extend(
            (w["failed_request_ns"], w["retry_notice_ns"], w["next_request_ns"])
            for w in item.get("windows", [])
        )
    thread = read(repair / "thread.json").get("thread_id")
    decisions = repair / "decision_times.jsonl"
    if thread and decisions.exists():
        turns = set()
        with decisions.open() as f:
            for line in f:
                if line.endswith("\n"):
                    turns.add(json.loads(line)["turn_id"])
        for turn in turns:
            windows.extend(turn_retry_windows(repair, thread, turn))
    return [(a / 1e9, c / 1e9) for a, _, c in windows]


VERSION = 2


def planner_start(root):
    trace = root / "agent_trace"
    launched = read(trace / "planner_started.json").get("started_unix")
    if isinstance(launched, (int, float)) and math.isfinite(launched):
        return launched, "planner_process_spawn"
    # Before the spawn receipt existed, the isolated planner observer started
    # immediately before Popen. Do not use host/operator/repair/chat-bind times.
    result = root / "task/result.json"
    if not result.exists() and not (root / "task").is_dir():
        return None, None
    starts = []
    for o in read(trace / "summary.json").get("observers", {}).values():
        if o.get("role") == "planner" and (o.get("source") or {}).get("kind") == "planner":
            if value := o.get("observer_started_utc"):
                starts.append(datetime.fromisoformat(value).timestamp())
    if starts:
        return min(starts), "estimated_planner_trace_start"
    # Older untraced products recorded elapsed wall time in their result.
    elapsed = read(result).get("wall_seconds")
    end = stamp(result)
    if end is not None and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
        return end - elapsed, "estimated_planner_result_wall"
    return None, None


class Clock:
    def __init__(self, root, job=None):
        self.root, self.job = Path(root), job
        self.files = {}
        self.retry_state = None

    def measure(self, now=None, *, fresh_retries=False):
        root, job = self.root, self.job
        now = time.time() if now is None else now
        life = read(root / "host/lifecycle.json")
        req = read(job / "request.json") if job else {}
        start, source = planner_start(root)
        base = dict(version=VERSION, seconds=None, start_source=source, start_unix=start)
        if "thinking_limit_seconds" in req:
            base["limit_seconds"] = req["thinking_limit_seconds"]
        if start is None:
            if (root / "task/result.json").is_file() or (root / "task/session.json").is_file():
                return dict(base, status="missing_planner_start")
            return dict(base, status="not_started")
        ends = {"planner_result": stamp(root / "task/result.json")}
        if job:
            ends.update(
                thinking_limit=read(job / "thinking_limit.json").get("observed_unix"),
                operator_stop=stamp(job / "stop"),
                stop_decision=stamp(job / "stop_reason.json"),
            )
        else:
            ends["external_stop"] = stamp(root / "STOP")
        ends = {k: v for k, v in ends.items() if v is not None}
        if not ends and life.get("ended_unix"):
            ends["host_end"] = life["ended_unix"]
        if not ends and job:
            closed = read(job / "closed.json")
            if closed.get("time"):
                ends["worker_end"] = closed["time"]
        end_source, end = (
            min(ends.items(), key=lambda pair: pair[1]) if ends else ("live", now)
        )
        base.update(end_unix=end, end_source=end_source, wall_seconds=end - start)
        if end < start:
            return dict(base, status="inconsistent_clock")

        spans, steps, open_count = [], 0, 0
        for p in (root / "host/evidence/trajectories").glob("*/manifest.json"):
            stat = p.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if self.files.get(p, (None,))[0] != signature:
                m = read(p)
                if not m.get("started_at"):
                    return dict(base, status="incomplete_execution_evidence")
                parse = datetime.fromisoformat
                self.files[p] = (
                    signature,
                    parse(m["started_at"]).timestamp(),
                    parse(m["finished_at"]).timestamp()
                    if m.get("finished_at")
                    else None,
                    m.get("completed_steps") or 0,
                )
            _, a, b, n = self.files[p]
            open_count += b is None
            steps += n
            spans.append((a, end if b is None else b))
        quality = "host_trajectory_manifest"
        # Before host trajectory recording existed, the controller wrote the command
        # artifact before the RPC and the execution receipt after it. Label this
        # as an estimate, and require coverage of every applied host step.
        host = read(root / "host/host.json")
        if not spans and life.get("ended_unix") and host.get("applied_steps"):
            legacy = []
            for receipt in (root / "host/control/logs").glob("*/**/execution.json"):
                a = stamp(receipt.with_name("trajectory.json"))
                b = stamp(receipt)
                n = read(receipt).get("completed_steps")
                if a is None or not (start <= a < b <= end) or not isinstance(n, int):
                    break
                legacy.append((a, b, n))
            else:
                if sum(x[2] for x in legacy) == host["applied_steps"]:
                    spans = [(a, b) for a, b, _ in legacy]
                    steps = host["applied_steps"]
                    quality = "estimated_from_command_and_receipt_file_times"
        # A final report must not treat a missing set of execution clips as zero execution.
        if life.get("ended_unix") and (
            open_count or host.get("applied_steps", 0) != steps
        ):
            return dict(
                base,
                status="incomplete_execution_evidence",
                recorded_steps=steps,
                host_steps=host.get("applied_steps"),
            )
        # Refresh potentially late DB rows; never count an overlapping retry twice.
        if fresh_retries or not self.retry_state or time.monotonic() - self.retry_state[0] >= 2 or ends:
            self.retry_state = time.monotonic(), retries(root)
        from .request_windows import windows
        failed = windows(root / "task", end) + windows(root / "repair", end)
        service = spans + self.retry_state[1] + failed
        compact = online_compaction_spans(root / "task", end)
        manual = [(w["start_ns"] / 1e9, w["end_ns"] / 1e9)
                  for w in read(root / "operator_first_output.json").get("windows", [])]
        other = service + compact + manual
        slow = slow_first_output_spans(root / "task", end)
        cap = req.get("slow_first_output_cap_seconds")
        adjusted = slow
        reporting = {}
        if cap == 4:
            adjusted = capped_slow_exclusions(slow, other, start, end, cap)
            reporting["slow_first_output_cap_seconds"] = cap
            limit = req["thinking_limit_seconds"]
            full = end - start - union_seconds(other + adjusted, start, end)
            if ends and full > limit:
                end = budget_boundary(start, end, other + adjusted, limit)
                reporting.update(uncut_thinking_seconds=full, uncut_end_unix=base["end_unix"],
                                 uncut_end_source=end_source)
                end_source = "net_budget_cutoff"
                base.update(end_unix=end, end_source=end_source, wall_seconds=end-start)
            reporting["included_slow_first_output_seconds"] = (
                union_seconds(other + slow, start, end) - union_seconds(other + adjusted, start, end))
        execution = union_seconds(spans, start, end)
        unavailable = union_seconds(service, start, end)
        total_excluded = union_seconds(service + compact, start, end)
        combined = union_seconds(other, start, end)
        net_excluded = union_seconds(other + adjusted, start, end)
        # A per-run, post-review correction affects the published clock only.
        # Retain the enforced budget clock and do not restore overlaps with other exclusions.
        if cap is None and slow and end_source == "planner_result" and read(root / "reporting_time_policy.json") == {
            "run_id": root.name, "include_slow_first_output": True
        }:
            reporting = dict(budget_thinking_seconds=end - start - net_excluded,
                             included_slow_first_output_seconds=net_excluded - combined)
            net_excluded = combined
        return dict(
            base,
            status="final" if ends else "live",
            trajectory_count=sum(a < end for a, _ in spans),
            execution_source=quality,
            execution_seconds=execution,
            raw_non_execution_seconds=end - start - execution,
            excluded_retry_seconds=unavailable - execution,
            **({"excluded_compaction_seconds": total_excluded - unavailable} if compact else {}),
            **({"excluded_operator_first_output_seconds": combined - total_excluded} if manual else {}),
            **({"excluded_slow_first_output_seconds": net_excluded - combined} if slow else {}),
            **reporting,
            seconds=end - start - net_excluded,
        )


_RUNS = Path(__file__).resolve().parents[1] / "runs"
EVAL = _RUNS / "evaluation"


def job_roots():
    return (_RUNS / "studio",)


def job_for(root):

    root = Path(root).resolve()
    if root.parent != EVAL:
        return None
    return next((base / root.name for base in job_roots()
                 if (base / root.name / "request.json").is_file()), None)


def backfill(root, job=None):
    """Patch derived values only; never regenerate unrelated historical evidence."""
    from roboeden_runtime._io import atomic_json

    report = root / "report.json"
    if job and not (job / "closed.json").exists():
        return None
    if not job and not report.exists():
        return None
    value = Clock(root, job).measure()
    if report.exists():
        data = json.loads(report.read_text())
        if data.get(KEY) != value:
            atomic_json(report, {**data, KEY: value})
    if job and read(job / FILE) != value:
        atomic_json(job / FILE, value)
    return value


if __name__ == "__main__":

    for name in sorted(
        {p.name for p in EVAL.glob("*") if p.is_dir()}
        | {p.name for base in job_roots() for p in base.glob("web-*") if p.is_dir()}
    ):
        root = EVAL / name
        value = backfill(root, job_for(root))
        if value:
            print(name, value["status"], value["seconds"])
