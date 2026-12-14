"""Cache and audit a single vision-model JSON request."""

import base64
import hashlib
import json
import os
from pathlib import Path
import time

from .visuals import ReferenceView, fields, label

from .artifacts import digest, write_json
from .transcript import Transcript
from .check_tools import binding


def _connection_settings():
    config_path = (os.environ.get("ROBOEDEN_TASK_DESIGN_LLM_CONFIG")
                   or os.environ.get("PYRMDP_LLM_CONFIG"))
    config = {}
    if config_path:
        import yaml

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        if not isinstance(config, dict):
            raise ValueError("Task design model configuration must be a YAML mapping")
    api_key = (os.environ.get("ROBOEDEN_TASK_DESIGN_API_KEY") or os.environ.get("PYRMDP_API_KEY")
               or config.get("api_key") or os.environ.get("OPENAI_API_KEY"))
    base_url = (os.environ.get("ROBOEDEN_TASK_DESIGN_BASE_URL") or os.environ.get("PYRMDP_BASE_URL")
                or config.get("base_url") or os.environ.get("OPENAI_BASE_URL"))
    return api_key, base_url


def read_visuals(source):
    """Preserve single-image cache keys for retained designs and feedback."""
    if isinstance(source, Path):
        return [(None, source.read_bytes())]
    if not isinstance(source, list) or not source:
        raise ValueError("Expected a nonempty list of named RGB views")
    return [(view.camera_name if view.state == "initial" else ReferenceView(view.camera_name, view.state),
             view.image.read_bytes()) for view in source]


def visual_identity(images):
    if len(images) == 1 and images[0][0] is None:
        return {"image_sha256": hashlib.sha256(images[0][1]).hexdigest()}
    return {"views": [{**fields(name), "sha256": hashlib.sha256(image).hexdigest()}
                      for name, image in images]}


def visual_content(images):
    content = []
    for name, image in images:
        if name is not None:
            content.append({"type": "text", "text": label(name)})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(image).decode(), "detail": "high"}})
    return content


def request_fingerprint(prompt, visuals, model, max_tokens, reasoning_effort):
    return digest(dict(prompt=prompt, **visuals, model=model, max_tokens=max_tokens,
                       reasoning_effort=reasoning_effort))


def check_tool_receipt(prompt, tasks, metadata):
    if "sequence_check" in prompt or "local_sequence" in prompt:
        expected = materialize_response(prompt, metadata.get("acknowledgment"), metadata)
        if tasks != expected:
            raise ValueError("Final Sequence result differs from checked draft")
    if "inventory_check" in prompt:
        from roboeden.services.mcps.imagine_inventory.server import require_check
        require_check(tasks, metadata.get("object_checks", []))


def materialize_response(prompt, raw, metadata):
    if "local_sequence" in prompt:
        from roboeden.services.mcps.local_sequence.server import materialize
        return materialize(prompt["local_sequence"], raw, metadata.get("local_checks", []))
    if "sequence_check" in prompt:
        from roboeden.services.mcps.sequence_check.server import materialize
        return materialize(prompt["sequence_check"], raw, metadata.get("sequence_checks", []))
    return raw


def recorded_settings(record):
    """Old SDK requests did not send an effort; old login requests recorded it."""
    return dict(model=record.get("requested_model"), reasoning_effort=record.get("reasoning_effort", "default"))


def matches_request(record, prompt, visuals, model, max_tokens, reasoning_effort):
    key = record.get("input_sha256")
    if key == request_fingerprint(prompt, visuals, model, max_tokens, reasoning_effort):
        return True
    # Reuse an older key only when retained metadata independently confirms the same settings.
    if recorded_settings(record) != dict(model=model, reasoning_effort=reasoning_effort):
        return False
    return key == digest(dict(prompt=prompt, **visuals, model=model, max_tokens=max_tokens, temperature=0.2))


def evidence_bytes(ref):
    data = Path(ref['path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != ref['sha256']:
        raise ValueError('Evidence changed before model request: ' + ref['id'])
    return data


def request_json(prompt, image_path, folder, model, max_tokens, timeout, *, reasoning_effort):
    """One semantic request; SDK transport retries do not alter its content."""
    images = read_visuals(image_path)
    visual_key = visual_identity(images)
    fingerprint = request_fingerprint(prompt, visual_key, model, max_tokens, reasoning_effort)
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / 'response.json'
    if cached.exists():
        saved = json.loads(cached.read_text())
        if not matches_request(saved, prompt, visual_key, model, max_tokens, reasoning_effort):
            raise ValueError('Cached response differs from current input; choose a new output directory')
        check_tool_receipt(prompt, saved['result'], saved)
        return saved['result']
    if (folder / 'response_metadata.json').exists():
        raise ValueError('A previous invalid model response is retained; semantic regeneration is disabled')
    previous_prompt = folder / 'prompt.json'
    if previous_prompt.exists() and json.loads(previous_prompt.read_text()) != prompt:
        raise ValueError('Existing request prompt differs; choose a new output directory')
    if (folder / "conversation.jsonl").exists():
        raise ValueError("Previous attempt retained; choose a fresh output directory")
    trace = Transcript(folder)
    trace.emit("request_started", input_sha256=fingerprint, model=model, reasoning_effort=reasoning_effort,
               max_tokens=max_tokens, timeout_seconds=timeout)
    try:
        trace.inputs(prompt, images, evidence_bytes)
        write_json(previous_prompt, prompt)
        if model.startswith("codex:"):
            from .login_model import complete
            raw, backend = complete(prompt, images, model.removeprefix("codex:"), timeout, reasoning_effort, trace=trace)
        else:
            raw, backend = _sdk_complete(prompt, images, model, max_tokens, timeout, reasoning_effort, trace=trace)
        (folder / 'response.raw.txt').write_text(raw)
        metadata = {'input_sha256': fingerprint, 'requested_model': model, 'reasoning_effort': reasoning_effort, **backend,
                    'elapsed_seconds': round(time.monotonic() - trace.start, 2),
                    'semantic_attempts': 1, 'feedback_correction': False}
        write_json(folder / 'response_metadata.json', metadata)
        if metadata['finish_reason'] != 'stop':
            raise ValueError('Incomplete model response: ' + str(metadata['finish_reason']))
        # The local checker has the actionable diagnostic even when the model
        # answers in prose. Never turn an invalid patch into a graph update.
        checks = metadata.get("local_checks") or []
        if "local_sequence" in prompt and checks and checks[-1].get("ok") is False:
            raise ValueError("Local sequence rejected: " + str(checks[-1].get("error", ""))[:800])
        acknowledgment = json.loads(raw)
        parsed = materialize_response(prompt, acknowledgment, metadata)
        if "sequence_check" in prompt or "local_sequence" in prompt:
            metadata["acknowledgment"] = acknowledgment
        check_tool_receipt(prompt, parsed, metadata)
        write_json(cached, {**metadata, 'result': parsed})
    except BaseException as error:
        trace.emit("request_failed", error_type=type(error).__name__)
        raise
    trace.emit("request_completed", finish_reason=backend['finish_reason'])
    return parsed


def _sdk_complete(prompt, images, model, max_tokens, timeout, reasoning_effort, *, trace):
    api_key, base_url = _connection_settings()
    if not api_key:
        raise ValueError('Configured model credential is missing')
    from openai import OpenAI

    visuals = visual_content(images)
    for ref in prompt.get('evidence_images', []):
        data = evidence_bytes(ref)
        url = 'data:' + ref['content_type'] + ';base64,' + base64.b64encode(data).decode()
        visuals.extend([{'type': 'text', 'text': 'Evidence image ' + ref['id']},
                        {'type': 'image_url', 'image_url': {'url': url, 'detail': 'high'}}])
    with OpenAI(api_key=api_key, base_url=base_url,
                timeout=timeout, max_retries=1) as client:
        options = dict(model=model, **(dict(temperature=0.2, max_tokens=max_tokens) if reasoning_effort == "default"
                                      else dict(reasoning_effort=reasoning_effort, max_completion_tokens=max_tokens)))
        messages = [dict(role="system", content=prompt["system"]),
                    dict(role="user", content=[*visuals, {"type": "text", "text": prompt["user"]}])]
        checker = binding(prompt)
        if checker:
            from .sdk_inventory import complete_checked
            return complete_checked(client, options, messages, checker, timeout, trace)
        response = client.chat.completions.create(**options, messages=messages)
    raw = response.choices[0].message.content or ''
    trace.emit('assistant', text=raw)
    return raw, dict(model=response.model, finish_reason=response.choices[0].finish_reason,
                     usage=response.usage.model_dump() if response.usage else None)
