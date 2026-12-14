"""Host-side timing of explicit Codex planner compaction items (Online only)."""
import json
from pathlib import Path
import threading
import time


class Compactions:
    def __init__(self, directory):
        self.file = Path(directory) / "online_compactions.jsonl"
        self.lock = threading.Lock()
        self.active = {}
        self.closed = []

    def observe(self, message):
        params = message.get("params", {})
        method = message.get("method")
        item = params.get("item") or {}
        if method not in ("item/started", "item/completed", "turn/completed"):
            return
        if method != "turn/completed" and item.get("type") != "contextCompaction":
            return
        turn = (params.get("threadId"), params.get("turnId") or (params.get("turn") or {}).get("id"))
        key = (*turn, item.get("id"))
        with self.lock:
            wall, mono = time.time(), time.monotonic()
            if method == "item/started":
                if key in self.active:
                    return
                self.active[key] = mono
                events = [(key, "start")]
            else:
                keys = ([key] if key in self.active else []) if method == "item/completed" else [
                    k for k in self.active if k[:2] == turn]
                events = [(k, "end") for k in keys]
                for k in keys:
                    self.closed.append((self.active.pop(k), mono))
            if events:
                with self.file.open("a", encoding="utf-8") as f:
                    for k, kind in events:
                        print(json.dumps(dict(key=k, kind=kind, wall=wall)), file=f)

    def outside(self, start):
        """Monotonic age of a request excluding overlapping compaction spans."""
        with self.lock:
            now = time.monotonic()
            cursor, elapsed = start, 0.
            for a, b in sorted(self.closed + [(a, now) for a in self.active.values()]):
                if b > cursor:
                    elapsed += max(0., a - cursor)
                    cursor = max(cursor, b)
            return elapsed + max(0., now - cursor)
