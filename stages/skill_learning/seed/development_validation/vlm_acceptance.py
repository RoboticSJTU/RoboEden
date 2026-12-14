"""Image-only, fail-closed acceptance for an operator observation."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

VERDICTS = {"pass", "fail", "uncertain"}
MAX_RESPONSE = 1_000_000


@dataclass(frozen=True)
class Config:
    base_url: str
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "medium"
    api_key_env: str = "OPENAI_API_KEY"
    api_key_file: Path | None = None
    timeout: float = 120.0

    def endpoint(self):
        parts = urlsplit(self.base_url)
        if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
        return self.base_url.rstrip("/") + "/responses"

    def key(self):
        value = self.api_key_file.read_text().strip() if self.api_key_file else os.environ.get(self.api_key_env, "").strip()
        if not value or "\n" in value or "\r" in value:
            raise ValueError("Missing or invalid API key")
        return value


@dataclass(frozen=True)
class ImageInput:
    camera: str
    data: bytes
    mime_type: str = "image/png"

    @classmethod
    def from_path(cls, path, camera=None):
        path = Path(path)
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(path.suffix.lower())
        if not mime:
            raise ValueError("Supported image paths: PNG, JPEG, WebP")
        return cls(camera or path.stem, path.read_bytes(), mime)


def _http(endpoint, headers, payload, timeout):
    request = Request(endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urlopen(request, timeout=timeout) as response:
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("Response exceeds size bound")
    return json.loads(raw)


def _conditions(target):
    if not isinstance(target, dict) or set(target) != {"task", "target_state", "conditions"}:
        raise ValueError("Target requires exactly task, target_state, conditions")
    if any(not isinstance(target[k], str) or not target[k].strip() for k in ("task", "target_state")):
        raise ValueError("Task and target_state must be nonempty descriptions")
    conditions = target["conditions"]
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("At least one target/retained condition is required")
    ids = []
    for item in conditions:
        if not isinstance(item, dict) or set(item) != {"id", "description"} or any(not isinstance(v, str) or not v.strip() for v in item.values()):
            raise ValueError("Each condition requires nonempty id and description")
        ids.append(item["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate condition IDs")
    return ids


def _parse(response, ids):
    if response.get("status") != "completed":
        raise ValueError("Responses request not completed")
    fragments = []
    for output in response.get("output", []):
        if output.get("type") == "message" and output.get("role") == "assistant":
            for item in output.get("content", []):
                if item.get("type") == "refusal":
                    raise ValueError("Model refusal")
                if item.get("type") == "output_text":
                    fragments.append(item["text"])
    return validate_result(json.loads("".join(fragments)), ids)


def validate_result(result, ids):
    if not isinstance(result, dict) or set(result) != {"verdict", "conditions", "summary"}:
        raise ValueError("Invalid result fields")
    if result["verdict"] not in VERDICTS or not isinstance(result["summary"], str) or not result["summary"].strip():
        raise ValueError("Invalid verdict or summary")
    found = []
    if not isinstance(result["conditions"], list):
        raise ValueError("Invalid condition list")
    for item in result["conditions"]:
        if not isinstance(item, dict) or set(item) != {"id", "verdict", "evidence"} or item["verdict"] not in VERDICTS or not isinstance(item["evidence"], str) or not item["evidence"].strip():
            raise ValueError("Invalid condition evidence")
        found.append(item["id"])
    if len(found) != len(ids) or set(found) != set(ids):
        raise ValueError("Missing, duplicate or unexpected conditions")
    states = [item["verdict"] for item in result["conditions"]]
    aggregate = "fail" if "fail" in states else "uncertain" if "uncertain" in states else "pass"
    if result["verdict"] != aggregate:
        raise ValueError("Overall verdict contradicts conditions")
    return result


class VisualAcceptance:
    """Validate the observation and store the same receipt for every reviewer."""
    def assess(self, images, target, *, observation_id, operator_id, evidence_path=None):
        """Call only after operator completion and a fresh robot observation.

        target is descriptive text only; no simulator predicate values are accepted.
        The caller guarantees observation freshness and configured robot cameras.
        """
        ids = _conditions(target)
        if len(json.dumps(target)) > 24000:
            raise ValueError("Target descriptions exceed bound")
        images = list(images)
        if not images or any(not isinstance(i, ImageInput) or not i.data or i.mime_type not in {"image/png", "image/jpeg", "image/webp"} for i in images):
            raise ValueError("Nonempty robot RGB images required")
        prompt = ("Judge the current robot RGB images against the specified state and ALL retained conditions. "
                  "Use only visible image evidence and the supplied descriptions. Do not assume execution completion proves effects. "
                  "Occlusion, ambiguity or a condition requiring unavailable evidence means uncertain. "
                  "Accept reasonable deviations consistent with task semantics. Return JSON with exactly verdict, conditions, summary. "
                  "Each conditions item must have exactly id, verdict, evidence. Verdicts: pass/fail/uncertain. "
                  "Include every condition ID once. Overall fail if any fail; otherwise uncertain if any uncertain; otherwise pass.\n" + json.dumps(target))
        metadata = {"model": self.config.model, "reasoning_effort": self.config.reasoning_effort,
                    "observation_id": str(observation_id)[:256], "operator_id": str(operator_id)[:256],
                    "images": [{"camera": i.camera[:128], "sha256": hashlib.sha256(i.data).hexdigest(), "bytes": len(i.data)} for i in images],
                    "condition_ids": ids, "target": target,
                    "started_at": datetime.now(timezone.utc).isoformat(), "target_sha256": hashlib.sha256(json.dumps(target, sort_keys=True).encode()).hexdigest()}
        started = time.monotonic()
        try:
            result = validate_result(self._judge(prompt, images, metadata, ids), ids)
            # Never persist credentials, raw responses, or exception messages.
            if len(json.dumps(result)) > 32000:
                raise ValueError("Evidence exceeds bound")
        except Exception as exc:
            result = {"verdict": "uncertain", "conditions": [{"id": i, "verdict": "uncertain", "evidence": "Acceptance unavailable or invalid"} for i in ids],
                      "summary": "Acceptance unavailable or invalid", "error_type": type(exc).__name__}
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        metadata["latency_seconds"] = round(time.monotonic() - started, 6)
        record = {"request": metadata, "result": result}
        if evidence_path:
            path = Path(evidence_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=2) + "\n")
        return record


class AcceptanceClient(VisualAcceptance):
    def __init__(self, config: Config, transport: Callable = _http):
        self.config, self.transport = config, transport

    def _judge(self, prompt, images, metadata, ids):
        content = [{"type": "input_text", "text": prompt}]
        for image in images:
            content += [{"type": "input_text", "text": "Robot camera: " + image.camera},
                        {"type": "input_image", "image_url": "data:" + image.mime_type + ";base64," + base64.b64encode(image.data).decode(), "detail": "high"}]
        payload = {"model": self.config.model, "reasoning": {"effort": self.config.reasoning_effort},
                   "store": False, "input": [{"role": "user", "content": content}],
                   "text": {"format": {"type": "json_object"}}, "max_output_tokens": 4000}
        response = self.transport(self.config.endpoint(), {"Authorization": "Bearer " + self.config.key(), "Content-Type": "application/json"}, payload, self.config.timeout)
        if isinstance(response.get("id"), str):
            metadata["response_id"] = response["id"][:256]
        return _parse(response, ids)


def assess_observation(client, observation, target, *, camera_names, operator_id, evidence_path=None):
    """Select explicit robot cameras and encode RGB only, never extras/depth/truth.

    Accepts the runtime observation's images (camera.name and camera.rgb). Pillow
    is imported lazily; path-based CLI and transport tests need no imaging package.
    """
    from PIL import Image
    names = set(camera_names)
    if not names:
        raise ValueError("Explicit configured robot camera names required")
    images = []
    for camera in observation.images:
        if camera.name in names:
            stream = io.BytesIO()
            Image.fromarray(camera.rgb).convert("RGB").save(stream, format="PNG")
            images.append(ImageInput(camera.name, stream.getvalue()))
    if {i.camera for i in images} != names:
        raise ValueError("Missing configured camera")
    return client.assess(images, target, observation_id=observation.extras["observation_id"], operator_id=operator_id, evidence_path=evidence_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Use a legacy Responses endpoint instead of the ChatGPT reviewer")
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observation-id", required=True)
    parser.add_argument("--operator-id", required=True)
    args = parser.parse_args()
    if args.base_url:
        client = AcceptanceClient(Config(args.base_url, args.model, args.reasoning_effort, args.api_key_env, args.api_key_file))
    else:
        from .chatgpt_acceptance import ChatGPTAcceptanceClient, ChatGPTConfig
        client = ChatGPTAcceptanceClient(ChatGPTConfig(args.model, args.reasoning_effort))
    record = client.assess([ImageInput.from_path(p) for p in args.image], json.loads(args.target.read_text()), observation_id=args.observation_id, operator_id=args.operator_id, evidence_path=args.output)
    print(json.dumps({"verdict": record["result"]["verdict"], "evidence_file": str(args.output)}))
    return {"pass": 0, "fail": 1, "uncertain": 2}[record["result"]["verdict"]]


if __name__ == "__main__":
    # The ChatGPT implementation imports ImageInput from the package module.
    from .vlm_acceptance import main as cli
    raise SystemExit(cli())
