"""Read-only projection of the planner's delivered frames and tool decisions.

The live simulator camera is deliberately not a source for this index.
"""

from collections import OrderedDict
import json
from pathlib import Path
import re
from threading import RLock

CAM = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
IMAGE = re.compile(r"[0-9a-f]{20}\.(?:png|jpg)\Z")
LOCK = RLock()
CACHE = OrderedDict()


def hint_boxes(args):
    out = []

    def visit(value, label, depth):
        if depth > 10 or len(out) >= 100:
            return
        if isinstance(value, list):
            for child in value:
                visit(child, label, depth + 1)
        elif isinstance(value, dict):
            box, cam = value.get("bbox_xyxy"), value.get("camera_id")
            if (
                isinstance(cam, str)
                and CAM.fullmatch(cam)
                and isinstance(box, list)
                and len(box) == 4
                and all(type(n) in (int, float) and 0 <= n <= 1 for n in box)
                and box[0] < box[2]
                and box[1] < box[3]
            ):
                out.append(dict(camera=cam, label=label[:60], xyxy=box))
            for k, child in value.items():
                if isinstance(child, (dict, list)):
                    visit(child, k if k != "arguments" else label, depth + 1)

    visit(args, "hint", 0)
    return out


class Index:
    def __init__(self):
        self.offset = 0
        self.identity = None
        self.initial = {}
        self.latest = {}
        self.media = {}
        self.calls = {}

    def initial_packet(self, task):
        if self.initial:
            return
        try:
            data = json.loads((task / "input.json").read_bytes())
        except (FileNotFoundError, ValueError):
            return
        for camera, name in (data.get("images") or {}).items():
            if not CAM.fullmatch(camera) or not isinstance(name, str):
                continue
            p = Path(name)
            if p.name != f"camera-{camera}.png":
                continue
            token = "initial-" + camera
            self.media[token] = task / "initial" / p.name
            self.initial[camera] = dict(media=token, source="Initial input")
        self.latest = dict(self.initial)

    def apply(self, task, event):
        method = event.get("method")
        item = event.get("params", {}).get("item", {})
        if (
            method not in ("item/started", "item/completed")
            or item.get("type") != "mcpToolCall"
            or item.get("server") != "roboeden-skills"
        ):
            return
        key = item.get("id")
        if not isinstance(key, str) or not isinstance(item.get("tool"), str):
            return
        args = item.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        call = self.calls.get(key)
        if call is None:
            call = dict(
                number=len(self.calls) + 1,
                tool=item["tool"][:120],
                before=dict(self.latest),
                after={},
                status="dispatched",
                boxes=[],
                label="",
                target="",
                receipt=None,
            )
            self.calls[key] = call
        if args:
            call["boxes"] = hint_boxes(args)
            call["label"] = (
                str(args.get("name", ""))[:120]
                if item["tool"] == "run_online_skill"
                else ""
            )
            call["target"] = str(
                args.get("target_prompt") or args.get("destination") or ""
            )[:160]
        if method != "item/completed":
            return
        call["status"] = str(item.get("status", "returned"))[:40]
        camera = None
        for block in (item.get("result") or {}).get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                text = block.get("text", "")
                camera = (
                    text[8:].strip()
                    if isinstance(text, str) and text.startswith("Camera: ")
                    else None
                )
                if isinstance(text, str) and len(text) < 4000 and text.startswith("{"):
                    try:
                        receipt = json.loads(text)
                        if isinstance(receipt, dict) and isinstance(
                            receipt.get("status"), str
                        ):
                            call["receipt"] = receipt["status"][:60]
                    except ValueError:
                        pass
            elif block.get("type") == "image" and camera in self.initial:
                name = Path(str(block.get("path", ""))).name
                if IMAGE.fullmatch(name):
                    self.media[name] = task / "images" / name
                    call["after"][camera] = dict(
                        media=name, source=f"Action {call['number']} return"
                    )
                camera = None
        self.latest.update(call["after"])

    def update(self, task):
        p = task / "events.jsonl"
        stat = p.stat() if p.is_file() else None
        if stat:
            identity = (stat.st_dev, stat.st_ino)
            if self.identity != identity or stat.st_size < self.offset:
                self.__init__()
            self.identity = identity
        self.initial_packet(task)
        if stat and self.initial and stat.st_size > self.offset:
            with p.open("rb") as stream:
                stream.seek(self.offset)
                for row in stream:
                    if not row.endswith(b"\n"):
                        break  # A live writer may still be appending this record.
                    self.offset += len(row)
                    try:
                        self.apply(task, json.loads(row))
                    except (ValueError, TypeError, AttributeError):
                        continue
        return self


def _index(task):
    if task not in CACHE:
        CACHE[task] = Index()
    CACHE.move_to_end(task)
    if len(CACHE) > 12:
        CACHE.popitem(last=False)
    return CACHE[task].update(task)


def projection(task):
    with LOCK:
        i = _index(task)
        # Serialize inside the lock: HTTP readers must see a coherent decision snapshot.
        return json.loads(
            json.dumps(dict(initial=i.initial, calls=list(i.calls.values())))
        )


def media(task, token):
    with LOCK:
        p = _index(task).media.get(token)
        if p is None or not p.is_file() or p.resolve() != p.absolute():
            raise FileNotFoundError("No planner image with that identifier")
        return p
