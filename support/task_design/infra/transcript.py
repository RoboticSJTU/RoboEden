"""Append-only public conversation journal; never serialize transport credentials or reasoning."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import time

from .visuals import label


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Transcript:
    def __init__(self, folder):
        self.folder = folder
        self.start = time.monotonic()
        self.path = folder / "conversation.jsonl"
        self.path.touch(exist_ok=False)

    def emit(self, event, **data):
        row = {"utc": utc_now(), "elapsed_seconds": round(time.monotonic() - self.start, 6),
               "event": event, **data}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def media(self, data, mime="image/png"):
        checksum = sha256(data).hexdigest()
        extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[mime]
        path = self.folder / "media" / f"{checksum}.{extension}"
        path.parent.mkdir(exist_ok=True)
        if not path.is_file():
            path.write_bytes(data)
        return {"file": path.relative_to(self.folder).as_posix(), "sha256": checksum, "mime": mime}

    def inputs(self, prompt, images, evidence_bytes):
        self.emit("system", text=prompt["system"])
        content = []
        for camera, data in images:
            if camera is not None:
                content.append({"text": label(camera)})
            content.append(self.media(data))
        for ref in prompt.get("evidence_images", []):
            content.extend([{"text": "Evidence image " + ref["id"]},
                            self.media(evidence_bytes(ref), ref["content_type"])])
        self.emit("user", content=[*content, {"text": prompt["user"]}])
