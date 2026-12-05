"""Local experiment evidence for Codex chats, delegated threads and product planners.

Standalone (standard library only) so it also runs inside a stage mount namespace.
Each observer owns fresh output files; it never uses transcript content to select
another thread or to decide where to read or write.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

STAGES = {
    "simulation_human": 1,
    "capture": 1,
    "reconstruction": 2,
    "task_development": 3,
    "evaluation": 4,
}
SOURCE = Path(__file__).resolve()
REPO = SOURCE.parents[4]
UTC = timezone.utc


def iso(t):
    return datetime.fromtimestamp(t, UTC).isoformat(timespec="milliseconds")


def stamp(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def scrub(s):
    # Defense in depth, not a guarantee that arbitrary natural language is safe to publish.
    s = re.sub(
        r'(?i)(bearer\s+|(?:api[_-]?key|access_token|refresh_token|bridge_token|password)["\s]*[:=]["\s]*)([^"\s,;]+)',
        r"\1[REDACTED]",
        s,
    )
    s = re.sub(r"(?<![A-Za-z0-9_-])gAAAA[A-Za-z0-9_=-]{60,}", "[encrypted]", s)
    return re.sub(
        r"(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|data:[\w/+.-]+;base64,[A-Za-z0-9+/=]+)",
        "[REDACTED]",
        s,
    )


def atomic(folder, name, value):
    # Anchor at the opened directory. Never follow an output file supplied by a run.
    temp = "." + uuid.uuid4().hex
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=folder)
    with os.fdopen(fd, "w") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, name, src_dir_fd=folder, dst_dir_fd=folder)
    os.fsync(folder)


def subdir(parent, name):
    try:
        os.mkdir(name, 0o700, dir_fd=parent)
    except FileExistsError:
        pass
    return os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


def fresh_host_path(path):
    """A chat may bind before launch; only its evidence directory may exist."""
    path = Path(path)
    return not path.is_symlink() and (
        not path.exists()
        or (
            path.is_dir()
            and {p.name for p in path.iterdir()} == {"agent_trace"}
            and not (path / "agent_trace").is_symlink()
            and (path / "agent_trace").is_dir()
        )
    )


def claim_fresh_host(path):
    path = Path(path)
    if not fresh_host_path(path):
        raise FileExistsError("Use a fresh host output directory")
    path.mkdir(parents=True, exist_ok=True)
    # Two simultaneous launches must not share a world, even with different public outputs.
    (path / ".host-claimed").touch(exist_ok=False)


def checkout_revision():
    if os.environ.get("ROBOEDEN_TRACE_REVISION"):
        return os.environ["ROBOEDEN_TRACE_REVISION"]
    try:
        p = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def interval_total(intervals):
    total = 0.0
    last = float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, last))
        last = max(last, end)
    return round(total, 3)


def aggregate(trace, run, stage):
    """Publish a run index without following links or summing parallel wall intervals."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    fcntl.flock(trace, fcntl.LOCK_EX)
    try:
        observers, agents, intervals, starts = {}, {}, [], []
        for key in sorted(os.listdir(trace)):
            if not re.fullmatch("[0-9a-f]{32}", key):
                continue
            try:
                child = os.open(key, flags, dir_fd=trace)
                try:
                    source = os.open(
                        "summary.json",
                        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                        dir_fd=child,
                    )
                    with os.fdopen(source) as f:
                        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                            raise ValueError("Not a regular summary")
                        summary = json.load(f)
                    if (
                        summary.get("observer") != key
                        or summary.get("run") != run
                        or summary.get("stage") != stage
                    ):
                        raise ValueError("Unexpected observer metadata")
                finally:
                    os.close(child)
            except FileNotFoundError:
                continue  # Another observer is initializing or this run is being removed.
            except (OSError, ValueError, TypeError, AttributeError):
                observers[key] = {"gaps": ["Unreadable observer summary"]}
                continue
            observers[key] = {
                k: summary.get(k)
                for k in (
                    "role",
                    "source",
                    "checkout_commit",
                    "observer_status",
                    "last_flush_utc",
                    "observer_started_utc",
                    "exit_code",
                    "observer_wall_seconds",
                    "gaps",
                )
            }
            starts.append(summary["capture_from_utc"])
            for a in summary["agents"]:
                record = agents.setdefault(
                    a["thread_id"],
                    {
                        "thread_id": a["thread_id"],
                        "parent_thread_id": a["parent_thread_id"],
                        "role": a["role"],
                        "agent_path": a.get("agent_path"),
                        "model": a["model"],
                        "turns": {},
                        "transcripts": [],
                    },
                )
                record["transcripts"].append(key + "/" + a["transcript"])
                for tid, t in a["turns"].items():
                    if tid not in record["turns"] or t["end_epoch"] is not None:
                        record["turns"][tid] = t
        for a in agents.values():
            complete = [
                (t["start_epoch"], t["end_epoch"])
                for t in a["turns"].values()
                if t["end_epoch"] is not None
            ]
            a["confirmed_wall_seconds"] = interval_total(complete)
            intervals.extend(complete)
        atomic(
            trace,
            "summary.json",
            {
                "schema_version": 1,
                "stage": stage,
                "run": run,
                "handoffs": "handoffs/" if "handoffs" in os.listdir(trace) else None,
                "capture_from_utc": min(starts) if starts else None,
                "last_flush_utc": iso(time.time()),
                "last_confirmed_turn_end_utc": iso(max(e for _, e in intervals))
                if intervals
                else None,
                "confirmed_active_wall_seconds": interval_total(intervals),
                "observers": observers,
                "agents": agents,
            },
        )
    finally:
        fcntl.flock(trace, fcntl.LOCK_UN)


class Evidence:
    def __init__(self, run, role, since, revision, source=None):
        self.run, self.role, self.since = run, role, since
        self.stage = STAGES.get(run.parent.name)
        self.revision = revision
        self.source = source
        self.agents, self.errors, self.streams = {}, set(), {}
        self.begin = time.time()
        self.clock_start = time.monotonic()
        self.key = uuid.uuid4().hex
        run.mkdir(parents=True, exist_ok=True)
        if run.resolve() != run:
            raise ValueError("Refusing a linked run directory")
        fd = os.open(run, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            trace = subdir(fd, "agent_trace")
        finally:
            os.close(fd)
        self.trace = trace
        self.fd = subdir(trace, self.key)
        self.save("no_exit_receipt")

    def agent(self, identity, parent=None):
        identity = str(uuid.UUID(identity))
        if identity not in self.agents:
            self.agents[identity] = {
                "thread_id": identity,
                "parent_thread_id": parent,
                "model": None,
                "role": None,
                "turns": {},
                "transcript": identity + ".jsonl",
            }
        if parent:
            self.agents[identity]["parent_thread_id"] = parent
        return self.agents[identity]

    def emit(self, identity, row):
        if identity not in self.streams:
            fd = os.open(
                identity + ".jsonl",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=self.fd,
            )
            self.streams[identity] = os.fdopen(fd, "w", buffering=1)
        self.streams[identity].write(json.dumps(row, ensure_ascii=False) + "\n")

    def save(self, state, code=None):
        intervals = [
            (t["start_epoch"], t["end_epoch"])
            for a in self.agents.values()
            for t in a["turns"].values()
            if t.get("end_epoch") is not None
        ]
        for stream in self.streams.values():
            stream.flush()
            os.fsync(stream.fileno())
        atomic(
            self.fd,
            "summary.json",
            {
                "schema_version": 1,
                "stage": self.stage,
                "run": self.run.name,
                "role": self.role,
                "source": self.source,
                "checkout_commit": self.revision,
                "observer": self.key,
                "capture_from_utc": iso(self.since),
                "observer_started_utc": iso(self.begin),
                "last_flush_utc": iso(time.time()),
                "observer_wall_seconds": round(time.monotonic() - self.clock_start, 3),
                "observer_status": state,
                "exit_code": code,
                "confirmed_active_wall_seconds": interval_total(intervals),
                "agents": list(self.agents.values()),
                "gaps": sorted(self.errors),
            },
        )
        aggregate(self.trace, self.run.name, self.stage)

    def close(self, state, code=None):
        try:
            self.save(state, code)
        except FileNotFoundError:
            if self.run.exists():
                raise
        finally:
            for s in self.streams.values():
                s.close()
            os.close(self.fd)
            os.close(self.trace)


def local_files(home):
    # Only session log directories under this explicit run-owned home. Do not
    # walk auth, model caches, private deployments or sibling runs.
    for name in ("sessions", "archived_sessions"):
        for p in (home / name).glob("**/rollout-*.jsonl"):
            if p.resolve() == p and p.is_file():
                yield p


def indexed(home, root, created_since=0):
    # On a shared desktop never enumerate/read other chats' transcripts.
    db = home / "state_5.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)) as c:
        rows = c.execute(
            """WITH RECURSIVE family(id) AS (SELECT ? UNION
            SELECT child_thread_id FROM thread_spawn_edges JOIN family ON parent_thread_id=family.id)
            SELECT t.id,t.rollout_path,e.parent_thread_id FROM family f JOIN threads t ON t.id=f.id
            LEFT JOIN thread_spawn_edges e ON t.id=e.child_thread_id
            WHERE t.id=? OR COALESCE(t.created_at_ms, 1000*t.created_at) >= ?""",
            (root, root, int(created_since * 1000) - 1000),
        ).fetchall()
    for identity, path, parent in rows:
        p = Path(path) if path else None
        if (
            p is not None
            and p.resolve() == p
            and any(
                p.is_relative_to(home / n) for n in ("sessions", "archived_sessions")
            )
            and p.is_file()
        ):
            yield identity, p, parent
        else:
            yield identity, None, parent


def current_turn(path, identity):
    last = None
    with path.open("rb") as f:
        meta = json.loads(f.readline())
        if meta["type"] != "session_meta" or meta["payload"]["id"] != identity:
            raise ValueError("Thread identity does not match rollout")
        for line in f:
            if not line.endswith(b"\n"):
                break
            if not any(
                token in line
                for token in (
                    b"task_started",
                    b"task_complete",
                    b"turn_aborted",
                    b"task_aborted",
                )
            ):
                continue
            row = json.loads(line)
            if (
                row["type"] == "event_msg"
                and row["payload"].get("type") == "task_started"
            ):
                last = row["payload"]["turn_id"], stamp(row["timestamp"])
            elif (
                row["type"] == "event_msg"
                and row["payload"].get("type")
                in ("task_complete", "task_aborted", "turn_aborted")
                and last
                and row["payload"].get("turn_id", last[0]) == last[0]
            ):
                last = None
    if not last:
        raise ValueError("No persisted turn start; cannot bind this chat yet")
    return last


def text_parts(content):
    if isinstance(content, str):
        return scrub(content)
    return "\n".join(
        scrub(x["text"])
        if isinstance(x.get("text"), str)
        else ("[encrypted]" if x.get("type") == "encrypted_content" else "[attachment]")
        for x in content
        if isinstance(x, dict)
        and x.get("type") not in ("reasoning", "analysis", "summary_text")
    )


class Reader:
    def __init__(self, path, evidence, expected, parent):
        self.path, self.e, self.identity, self.parent = path, evidence, expected, parent
        self.offset = 0
        self.turn = None
        self.done = False
        self.verified = False
        self.model = self.role = None
        self.message_counts = {}
        self.inherited_ids = set()
        self.inherited_turns = set()

    def message(self, row, role, content, phase, source):
        if phase in ("analysis", "reasoning"):
            return False
        text = text_parts(content)
        if not text:
            return False
        # Codex can persist a UI item, a response item, and a final receipt for
        # the same message. Count occurrences per representation so intentional
        # repetitions in one turn are retained but transport echoes are not.
        digest = hashlib.sha256(text.encode()).digest()
        counts = self.message_counts.setdefault((role, digest), {})
        prior = max(counts.values(), default=0)
        counts[source] = counts.get(source, 0) + 1
        if counts[source] <= prior:
            return False
        self.e.emit(
            self.identity,
            dict(
                row, event="message", role=role, phase=phase, text=text, source=source
            ),
        )
        return True

    def poll(self, sources=None):
        changed = False
        with self.path.open("rb") as src:
            src.seek(self.offset)
            for line in src:
                if not line.endswith(b"\n"):
                    break  # Never consume a partially written row.
                obj = json.loads(line)
                kind, p, ts = obj["type"], obj.get("payload", {}), obj["timestamp"]
                if not self.verified and kind != "session_meta":
                    raise ValueError("Missing rollout identity")
                if kind == "session_meta":
                    if self.verified and p["id"] in self.inherited_ids:
                        self.offset += len(line)
                        continue
                    if p["id"] != self.identity:
                        raise ValueError("Rollout identity mismatch")
                    source = p.get("source")
                    sub = source.get("subagent", {}) if isinstance(source, dict) else {}
                    spawn = sub.get("thread_spawn", {}) if isinstance(sub, dict) else {}
                    self.parent = self.parent or spawn.get("parent_thread_id")
                    self.role = spawn.get("agent_role") or p.get("agent_role")
                    self.agent_path = spawn.get("agent_path")
                    if fork := p.get("forked_from_id"):
                        # A full-history spawn embeds parent headers and turns
                        # with new timestamps. Identify them from the already
                        # scoped parent log, never from a global lookup.
                        parent_path = (sources or {}).get(fork)
                        if fork != self.parent or not parent_path:
                            raise ValueError("Fork history is outside this run")
                        with parent_path.open("rb") as parent_file:
                            first = json.loads(parent_file.readline())
                            if (
                                first["type"] != "session_meta"
                                or first["payload"]["id"] != fork
                            ):
                                raise ValueError("Fork parent identity mismatch")
                            self.inherited_ids.add(fork)
                            for old in parent_file:
                                if not old.endswith(b"\n"):
                                    break
                                if (
                                    b"task_started" not in old
                                    and b"session_meta" not in old
                                ):
                                    continue
                                rec = json.loads(old)
                                payload = rec["payload"]
                                if (
                                    rec["type"] == "event_msg"
                                    and payload.get("type") == "task_started"
                                ):
                                    self.inherited_turns.add(payload["turn_id"])
                                if rec["type"] == "session_meta":
                                    self.inherited_ids.add(payload["id"])
                    self.offset += len(line)
                    self.verified = True
                    continue
                self.offset += len(line)
                when = stamp(ts)
                if when < self.e.since:
                    continue
                typ = p.get("type")
                if kind == "event_msg" and typ == "task_started":
                    self.turn = (
                        None if p["turn_id"] in self.inherited_turns else p["turn_id"]
                    )
                    self.message_counts.clear()
                if not self.turn:
                    continue
                a = self.e.agent(self.identity, self.parent)
                a["role"] = self.role or ("subagent" if self.parent else self.e.role)
                a["agent_path"] = self.agent_path
                if kind == "turn_context":
                    a["model"] = p.get("model") or a["model"]
                    changed = True
                t = a["turns"].setdefault(
                    self.turn,
                    {
                        "start_epoch": when,
                        "start_utc": ts,
                        "end_epoch": None,
                        "end_utc": None,
                        "status": "open",
                    },
                )
                row = {"utc": ts, "turn_id": self.turn}
                if kind == "event_msg" and typ in (
                    "task_complete",
                    "turn_aborted",
                    "task_aborted",
                ):
                    t.update(
                        end_epoch=when,
                        end_utc=ts,
                        status="completed" if typ == "task_complete" else "interrupted",
                        wall_seconds=round(max(0.0, when - t["start_epoch"]), 3),
                        reported_duration_ms=p.get("duration_ms"),
                    )
                    self.done = True
                    final = p.get("last_agent_message")
                    if isinstance(final, str):
                        self.message(
                            row, "assistant", final, "final_answer", "final_receipt"
                        )
                    row["event"] = typ
                elif kind == "event_msg" and typ == "task_started":
                    self.done = False
                    row["event"] = typ
                elif (
                    kind == "response_item"
                    and typ == "message"
                    and p.get("role") in ("user", "assistant")
                    and p.get("channel") not in ("analysis", "reasoning")
                ):
                    changed |= self.message(
                        row,
                        p["role"],
                        p.get("content", []),
                        p.get("phase"),
                        "response_item",
                    )
                    continue
                elif (
                    kind == "event_msg"
                    and typ == "item_completed"
                    and (ui := p.get("item", {})).get("type")
                    in ("UserMessage", "AgentMessage")
                ):
                    changed |= self.message(
                        row,
                        "user" if ui["type"] == "UserMessage" else "assistant",
                        ui.get("content", []),
                        ui.get("phase"),
                        "ui_item",
                    )
                    continue
                elif kind == "event_msg" and typ in ("user_message", "agent_message"):
                    changed |= self.message(
                        row,
                        "user" if typ == "user_message" else "assistant",
                        p.get("message", ""),
                        p.get("phase"),
                        "ui_message",
                    )
                    continue
                elif kind == "response_item" and typ == "agent_message":
                    row.update(
                        event="agent_message",
                        author=p.get("author"),
                        recipient=p.get("recipient"),
                        text=text_parts(p.get("content", [])),
                    )
                elif kind == "response_item" and typ in (
                    "function_call",
                    "custom_tool_call",
                ):
                    name = p.get("name", "")
                    row.update(event="tool_call", name=name, call_id=p.get("call_id"))
                    if name.rsplit(".", 1)[-1] in (
                        "spawn_agent",
                        "send_message",
                        "followup_task",
                        "send_message_to_thread",
                    ):
                        args = p.get("arguments", "{}")
                        args = json.loads(args) if isinstance(args, str) else args
                        args = args if isinstance(args, dict) else {}
                        row["delegation"] = {
                            k: scrub(v)
                            for k, v in args.items()
                            if isinstance(v, str)
                            and k
                            in ("target", "threadId", "message", "prompt", "task_name")
                        }
                elif kind == "response_item" and typ in (
                    "function_call_output",
                    "custom_tool_call_output",
                ):
                    row.update(event="tool_result", call_id=p.get("call_id"))
                elif (
                    kind == "event_msg"
                    and typ == "item_completed"
                    and (it := p.get("item", {})).get("type")
                    in (
                        "McpToolCall",
                        "CommandExecution",
                        "CollabAgentToolCall",
                        "FileChange",
                    )
                ):
                    if it.get("type") == "CollabAgentToolCall":
                        row["recipients"] = it.get("receiver_thread_ids", [])
                        if isinstance(it.get("prompt"), str):
                            row["delegation_text"] = scrub(it["prompt"])
                    row.update(
                        event="tool_finished",
                        item_id=it.get("id"),
                        tool=it.get("tool") or it["type"],
                        status=it.get("status"),
                        exit_code=it.get("exit_code"),
                    )
                else:
                    continue
                if "[encrypted]" in str(row):
                    self.e.errors.add(
                        f"{self.identity}: encrypted message content; see readable handoffs when supplied"
                    )
                self.e.emit(self.identity, row)
                changed = True
        return changed


class Collector:
    def __init__(self, run, home, role, since, revision, root=None, family_since=0):
        self.home, self.root, self.family_since = home, root, family_since
        source = (
            {"kind": "desktop", "root_thread_id": root}
            if root
            else {
                "kind": "planner" if role == "planner" else "isolated_codex",
                "session_home": str(home.relative_to(run)),
            }
        )
        self.e = Evidence(run, role, since, revision, source)
        self.run_identity = (run.stat().st_dev, run.stat().st_ino)
        self.readers = {}

    def tick(self):
        st = self.e.run.stat()
        if (st.st_dev, st.st_ino) != self.run_identity:
            raise RuntimeError("Run directory replaced; not recording its successor")
        changed = False
        if self.root:
            sources = indexed(self.home, self.root, self.family_since)
        else:
            sources = ((p.stem[-36:], p, None) for p in local_files(self.home))
        sources = list(sources)
        paths = {identity: path for identity, path, _ in sources}
        for identity, p, parent in sources:
            try:
                uuid.UUID(identity)
                missing = f"{identity}: indexed session file unavailable"
                if p is None:
                    self.e.errors.add(missing)
                    continue
                self.e.errors.discard(missing)
                r = self.readers.get(identity)
                if not r:
                    r = self.readers[identity] = Reader(p, self.e, identity, parent)
                r.path = p
                changed |= r.poll(paths)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                self.e.errors.add(f"{identity}: {type(exc).__name__}")
        if changed or self.e.errors:
            self.e.save("no_exit_receipt")
        return changed

    def finish(self, state, code=None):
        try:
            if self.e.run.exists():
                self.tick()
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            self.e.errors.add(type(exc).__name__)
        finally:
            if not self.e.agents:
                self.e.errors.add("No persisted agent turns observed")
            self.e.close(state, code)


@contextmanager
def recording(run, home, role):
    # Both the planner home and isolated CLI home must belong to this run.
    run = Path(run).absolute()
    home = Path(home).absolute()
    if home == run or not home.is_relative_to(run) or home.resolve() != home:
        raise ValueError("Use a run-local Codex home")
    collector = Collector(run, home, role, time.time(), checkout_revision())
    stop = threading.Event()

    def watch():
        while not stop.wait(0.75):
            try:
                collector.tick()
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                collector.e.errors.add(type(exc).__name__)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    result = {"exit_code": None}
    try:
        yield result
    finally:
        stop.set()
        watcher.join()
        code = result["exit_code"]
        collector.finish("exited" if code == 0 else "interrupted_or_failed", code)


def run_recorded(command, run, home, role, environment):
    with recording(run, home, role) as receipt:
        launched = time.time()
        proc = subprocess.Popen(command, env=environment)
        if role == "planner" and (STAGES.get(Path(run).parent.name) == 4 or
                any(entry in command[:5] for entry in ("roboeden_runtime.hosting.evaluation_planner",
                                                       "roboeden_runtime.hosting.repair_planner"))):
            # Do not create task/ before the product reserves its fresh output.
            try:
                fd = os.open(Path(run) / "agent_trace", os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    atomic(fd, "planner_started.json", {"started_unix": launched, "pid": proc.pid})
                finally:
                    os.close(fd)
            except OSError:
                proc.terminate()
                proc.wait()
                raise

        def forward(sig, _frame):
            # Terminal Ctrl-C already reaches Codex in our foreground group.
            # Leave the interactive UI in charge of cancelling its current turn.
            if (
                sig == signal.SIGINT
                and os.isatty(0)
                and os.tcgetpgrp(0) == os.getpgrp()
            ):
                return
            proc.send_signal(sig)

        old = {
            s: signal.signal(s, forward)
            for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
        }
        try:
            receipt["exit_code"] = proc.wait()
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
    rc = receipt["exit_code"]
    return rc if rc >= 0 else 128 - rc


def codex_owner():
    """Return a local Codex ancestor identity; PID alone can be recycled."""
    pid = os.getppid()
    while pid > 1:
        try:
            comm, rest = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)
            fields = rest.split()
            if comm.split(" (", 1)[-1] == "codex":
                return f"{pid}:{fields[19]}"
            pid = int(fields[1])
        except (OSError, IndexError, ValueError):
            break
    return ""


def owner_alive(owner):
    if not owner:
        return True
    pid, start = owner.split(":")
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()
        return fields[0] != "Z" and fields[19] == start
    except (OSError, IndexError):
        return False


def bind(run):
    tid = str(uuid.UUID(os.environ["CODEX_THREAD_ID"]))
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).resolve()
    sources = list(indexed(home, tid, time.time()))
    match = next(
        ((p, parent) for identity, p, parent in sources if identity == tid), None
    )
    if not match or match[0] is None:
        raise ValueError(
            "This chat has no available rollout in the local Codex thread index"
        )
    if match[1]:
        raise ValueError("Bind the dedicated parent chat, not a delegated subagent")
    turn, since = current_turn(match[0], tid)
    registry = home / "roboeden-trace-bindings"
    registry.mkdir(mode=0o700, exist_ok=True)
    # Bind the root for its lifetime, outside writable run products.
    binding = registry / (tid + ".json")
    unit = "roboeden-trace-" + tid
    with binding.open("a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        existing = f.read()
        if existing:
            owner = json.loads(existing)
            if owner["run"] != str(run):
                raise ValueError(
                    "This chat already owns another run; use a separate chat"
                )
        else:
            owner = {"run": str(run), "family_since": since}
            json.dump(owner, f)
            f.flush()
            os.fsync(f.fileno())
        active_command = ["systemctl", "--user", "is-active", "--quiet", unit]
        launched = None
        if subprocess.run(active_command, check=False).returncode:
            launched = iso(time.time())
            subprocess.run(
                [
                    "systemd-run",
                    "--user",
                    "--quiet",
                    "--collect",
                    "--unit",
                    unit,
                    sys.executable,
                    str(SOURCE),
                    "observe",
                    str(run),
                    str(home),
                    tid,
                    str(owner["family_since"]),
                    str(since),
                    codex_owner(),
                ],
                check=True,
            )
        # Wait for this specific turn, not a stale summary from another observer.
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                data = json.loads((run / "agent_trace/summary.json").read_text())
                recorded = data["agents"].get(tid, {})
                for link in recorded.get("transcripts", []):
                    key = link.split("/", 1)[0]
                    observer = data["observers"].get(key, {})
                    if observer.get("observer_status") != "no_exit_receipt":
                        continue
                    if (
                        launched is not None
                        and (observer.get("observer_started_utc") or "") < launched
                    ):
                        continue
                    scoped = json.loads(
                        (run / "agent_trace" / key / "summary.json").read_text()
                    )
                    if (
                        any(
                            a["thread_id"] == tid and turn in a["turns"]
                            for a in scoped["agents"]
                        )
                        and not subprocess.run(active_command, check=False).returncode
                    ):
                        return unit
            except FileNotFoundError:
                pass
            time.sleep(0.15)
        raise RuntimeError("No recorder receipt for this chat turn; inspect " + unit)


def write_handoff(run, recipient, message):
    """Keep an addressed copy before dispatch; never infer that it was delivered."""
    sender = str(uuid.UUID(os.environ["CODEX_THREAD_ID"]))
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")).resolve()
    if os.environ.get("ROBOEDEN_TRACE_RUN") != str(run) or home != run / ".codex":
        with closing(
            sqlite3.connect((home / "state_5.sqlite").as_uri() + "?mode=ro", uri=True)
        ) as db:
            ancestors = db.execute(
                """WITH RECURSIVE lineage(id) AS (SELECT ? UNION
                SELECT parent_thread_id FROM thread_spawn_edges JOIN lineage ON child_thread_id=lineage.id)
                SELECT id FROM lineage""",
                (sender,),
            ).fetchall()
        owners = [
            home / "roboeden-trace-bindings" / (str(uuid.UUID(a)) + ".json")
            for (a,) in ancestors
        ]
        if not any(
            p.is_file() and json.loads(p.read_text()).get("run") == str(run)
            for p in owners
        ):
            raise ValueError("This sender does not belong to this experiment")
    return _write_handoff(run, sender, recipient, message)


def write_evaluation_handoff(run, sender, recipient, message):
    """Record a handoff for a trusted host-owned, run-local product thread."""
    run = Path(run)
    paths = {"planner": "task/session.json", "skill-repair": "repair/thread.json"}
    if run.parent.name != "evaluation" or sender not in paths or recipient not in paths or sender == recipient:
        raise ValueError("Expected two distinct Stage 4 product roles")
    identity = json.loads((run / paths[sender]).read_text())["thread_id"]
    return _write_handoff(run, str(uuid.UUID(identity)), recipient, message)


def _write_handoff(run, sender, recipient, message):
    if not message.strip():
        raise ValueError("Provide the handoff text on stdin")
    trace = os.open(run / "agent_trace", os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        folder = subdir(trace, "handoffs")
        name = uuid.uuid4().hex + ".json"
        try:
            atomic(
                folder,
                name,
                {
                    "utc": iso(time.time()),
                    "sender_thread_id": sender,
                    "recipient": scrub(recipient),
                    "text": scrub(message),
                    "event": "prepared_handoff",
                },
            )
        finally:
            os.close(folder)
        aggregate(trace, run.name, STAGES[run.parent.name])
    finally:
        os.close(trace)
    return Path("agent_trace/handoffs") / name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for cmd in ("bind", "observe", "wrap", "handoff"):
        q = sub.add_parser(cmd)
        q.add_argument("run", type=Path)
        if cmd == "handoff":
            q.add_argument("recipient")
        if cmd == "observe":
            q.add_argument("home", type=Path)
            q.add_argument("thread")
            q.add_argument("family_since", type=float)
            q.add_argument("since", type=float)
            q.add_argument("owner", nargs="?", default="")
        if cmd == "wrap":
            q.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    run = args.run.absolute()
    if (
        run != run.resolve()
        or run.parent.name not in STAGES
        or run.parent.parent != REPO / "runs"
    ):
        p.error("Select one repository run: runs/<stage>/<id>")
    if args.op == "handoff":
        print(write_handoff(run, args.recipient, sys.stdin.read()))
        return
    if args.op == "bind":
        if os.environ.get("ROBOEDEN_TRACE_RUN") == str(run):
            print("Already recorded by the isolated launcher")
            return
        if os.environ.get("ROBOEDEN_TRACE_RUN"):
            p.error("This isolated launcher belongs to a different run")
        print("Recording this experiment turn:", bind(run))
        return
    if args.op == "wrap":
        cmd = args.command
        if cmd[:1] == ["--"]:
            cmd = cmd[1:]
        os.environ["ROBOEDEN_TRACE_RUN"] = str(run)
        raise SystemExit(
            run_recorded(
                cmd, run, Path(os.environ["CODEX_HOME"]), run.parent.name, os.environ
            )
        )
    c = Collector(
        run,
        args.home,
        run.parent.name,
        args.since,
        checkout_revision(),
        args.thread,
        args.family_since,
    )
    stopping = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.set())
    idle = 0
    try:
        while not stopping.is_set() and run.is_dir() and owner_alive(args.owner):
            try:
                changed = c.tick()
            except sqlite3.OperationalError:
                gap = "Thread index temporarily unreadable"
                if gap not in c.e.errors:
                    c.e.errors.add(gap)
                    c.e.save("no_exit_receipt")
                stopping.wait(0.75)
                continue
            root = c.readers.get(args.thread)
            finished = (
                root
                and root.done
                and all(r.done for r in c.readers.values() if r.identity in c.e.agents)
            )
            idle = idle + 1 if finished and not changed else 0
            if idle >= 3:
                break
            stopping.wait(0.75)
    finally:
        c.finish("stopped" if stopping.is_set() or idle < 3 else "turn_finished")


if __name__ == "__main__":
    main()
