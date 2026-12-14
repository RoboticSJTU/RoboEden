"""Read-only projection of the planner's delivered frames and tool decisions.

The live simulator camera is deliberately not a source for this index.
"""

import base64
from collections import OrderedDict
import hashlib
import json
import mimetypes
from pathlib import Path
import re
from threading import RLock

CAM = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
IMAGE = re.compile(r"[0-9a-f]{20}\.(?:png|jpg)\Z")
MIME_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp"}
LOCK = RLock()
CACHE = OrderedDict()


def _iter_result_blocks(content):
    """Yield raw MCP blocks, unwrapping Codex's JSON-stringified {"content": [...]} wrapper."""
    for block in content or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = block.get("text", "")
            if isinstance(text, str) and text.startswith('{"content":'):
                try:
                    parsed = json.loads(text)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict) and isinstance(parsed.get("content"), list):
                    for inner in parsed["content"]:
                        if isinstance(inner, dict):
                            yield inner
                    continue
        yield block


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
        self.inline_media = {}
        self.calls = {}
        self.log_actions = []
        self.log_cursor = 0
        self.log_mtime = None

    def _sync_control_log(self, task):
        """Read finished action IDs from host/control/logs/actions.jsonl as fallback when Codex truncates inline PNGs."""
        log_root = task.parent / "host" / "control" / "logs"
        actions_path = log_root / "actions.jsonl"
        if not actions_path.is_file():
            return
        mtime = actions_path.stat().st_mtime_ns
        if self.log_mtime == mtime:
            return
        self.log_mtime = mtime
        entries = []
        for row in actions_path.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(row)
            except ValueError:
                continue
            if rec.get("event") == "finished" and isinstance(rec.get("action_id"), str):
                entries.append((str(rec.get("action", "")), rec["action_id"]))
        self.log_actions = entries

    def _fallback_from_control_log(self, task, call):
        self._sync_control_log(task)
        if not self.log_actions:
            return
        log_root = (task.parent / "host" / "control" / "logs").resolve()
        want = call["label"] or call["tool"]
        matched_id = None
        for idx in range(self.log_cursor, len(self.log_actions)):
            act_name, act_id = self.log_actions[idx]
            if act_name == want or want.endswith(act_name) or act_name.endswith(want):
                matched_id = act_id
                self.log_cursor = idx + 1
                break
        if not matched_id:
            return
        act_dir = (log_root / matched_id).resolve()
        if not act_dir.is_relative_to(log_root) or not act_dir.is_dir():
            return
        cam_files = {
            "wrist": ("final_camera_0.png", "before_return_camera_0.png"),
            "external": ("final_camera_1.png", "before_return_camera_1.png"),
        }
        for cam, names in cam_files.items():
            if cam not in self.initial:
                continue
            for fname in names:
                p = act_dir / fname
                if p.is_file() and p.resolve() == p.absolute():
                    token = f"log-{matched_id[:16]}-{cam}.png"
                    self.media[token] = p
                    call["after"][cam] = dict(
                        media=token, source=f"Action {call['number']} return"
                    )
                    break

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
        for block in _iter_result_blocks((item.get("result") or {}).get("content", [])):
            if block.get("type") == "text":
                text = block.get("text", "")
                if isinstance(text, str) and text.startswith("Camera: "):
                    camera = text[8:].strip()
                elif isinstance(text, str) and not text.startswith("Observation: "):
                    camera = None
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
                raw_path = block.get("path")
                raw_data = block.get("data")
                if raw_path:
                    name = Path(str(raw_path)).name
                    if IMAGE.fullmatch(name):
                        self.media[name] = task / "images" / name
                        call["after"][camera] = dict(
                            media=name, source=f"Action {call['number']} return"
                        )
                elif isinstance(raw_data, str) and raw_data:
                    mime = str(block.get("mimeType") or "image/png").lower()
                    ext = MIME_EXT.get(mime)
                    if ext:
                        try:
                            payload = base64.b64decode(raw_data, validate=False)
                        except ValueError:
                            payload = b""
                        if payload:
                            digest = hashlib.sha256(payload).hexdigest()[:16]
                            token = f"inline-{digest}.{ext}"
                            self.inline_media[token] = (payload, mime)
                            call["after"][camera] = dict(
                                media=token, source=f"Action {call['number']} return"
                            )
                camera = None
        if len(call["after"]) < len(self.initial):
            self._fallback_from_control_log(task, call)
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


def media_content(task, token):
    with LOCK:
        idx = _index(task)
        if token in idx.inline_media:
            return idx.inline_media[token]
        p = idx.media.get(token)
        if p is None or not p.is_file() or p.resolve() != p.absolute():
            raise FileNotFoundError("No planner image with that identifier")
        return p.read_bytes(), mimetypes.guess_type(p)[0] or "application/octet-stream"
