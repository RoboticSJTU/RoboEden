"""Run an independent, image-only ChatGPT reviewer using the local Codex login."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from ..task_planner.run import DISABLED_FEATURES, command_for, task_environment
from ..task_planner.transport import AppServer
from .vlm_acceptance import VERDICTS, VisualAcceptance


@dataclass(frozen=True)
class ChatGPTConfig:
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "medium"
    timeout: float = 120


def verdict_schema(ids):
    verdict = {"type": "string", "enum": sorted(VERDICTS)}
    properties = {
        "verdict": verdict,
        "conditions": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "enum": ids},
                "verdict": verdict,
                "evidence": {"type": "string"},
            },
            "required": ["id", "verdict", "evidence"],
            "additionalProperties": False,
        }},
        "summary": {"type": "string"},
    }
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


class ChatGPTAcceptanceClient(VisualAcceptance):
    def __init__(self, config: ChatGPTConfig = ChatGPTConfig()):
        self.config = config

    def _judge(self, prompt, images, metadata, ids):
        metadata["backend"] = "chatgpt_subagent"
        settings = {
            "model": self.config.model,
            "model_reasoning_effort": self.config.reasoning_effort,
            "model_provider": "openai",
            "forced_login_method": "chatgpt",
            "cli_auth_credentials_store": "file",
            "web_search": "disabled",
            "project_doc_max_bytes": 0,
            "skills.include_instructions": False,
            "include_apps_instructions": False,
            "include_environment_context": False,
            "include_collaboration_mode_instructions": False,
            **{f"features.{name}": False for name in DISABLED_FEATURES},
        }
        with TemporaryDirectory(prefix="roboeden-review-") as temp:
            directory = Path(temp)
            content = [dict(type="text", text=prompt)]
            extensions = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
            for index, image in enumerate(images):
                path = directory / (str(index) + extensions[image.mime_type])
                path.write_bytes(image.data)
                content.extend([dict(type="text", text=f"Robot camera: {image.camera}"),
                                dict(type="localImage", path=str(path))])
            environment = task_environment(directory)
            for name in ("CODEX_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_BASE_URL"):
                environment.pop(name, None)
            # stderr can contain upstream details. The receipt records only the failure type.
            server = AppServer(command_for(settings), environment=environment, cwd=directory,
                               stderr=subprocess.DEVNULL)
            try:
                return self._run(server, directory, content, metadata, ids)
            finally:
                server.close()

    def _run(self, server, directory, content, metadata, ids):
        deadline = time.monotonic() + self.config.timeout

        def request(method, params):
            return server.request(method, params, timeout=deadline - time.monotonic())

        request("initialize", dict(clientInfo=dict(name="roboeden_visual_reviewer", version="1.0"),
                                   capabilities=dict(experimentalApi=True)))
        server.send(dict(method="initialized"))
        account = request("account/read", {"refreshToken": False}).get("account")
        if not account or account.get("type") != "chatgpt":
            raise PermissionError("ChatGPT login required")
        thread = request("thread/start", dict(
            model=self.config.model, cwd=str(directory), ephemeral=True, environments=[],
            baseInstructions="Independently assess the supplied RGB images and condition descriptions. "
                             "Use only those images and the text. Output only the requested JSON.",
            approvalPolicy="never", sandbox="read-only",
        ))
        thread_id = thread["thread"]["id"]
        metadata["thread_id"] = thread_id
        turn_id = request("turn/start", dict(
            threadId=thread_id, input=content, environments=[],
            effort=self.config.reasoning_effort, outputSchema=verdict_schema(ids),
        ))["turn"]["id"]
        metadata["turn_id"] = turn_id
        final = None
        while time.monotonic() < deadline:
            message = server.receive(deadline - time.monotonic())
            method = message.get("method")
            if method and "id" in message:
                server.send(dict(id=message["id"], error=dict(code=-32601, message="Reviewer tools are disabled")))
                raise RuntimeError("Unexpected reviewer tool request")
            params = message.get("params", {})
            if params.get("threadId") != thread_id:
                continue
            if method == "item/completed" and params.get("turnId") == turn_id:
                item = params.get("item", {})
                if item.get("type") == "agentMessage":
                    final = item["text"]
            if method == "turn/completed" and params["turn"]["id"] == turn_id:
                if params["turn"]["status"] != "completed" or final is None:
                    raise RuntimeError("Reviewer did not return a completed verdict")
                return json.loads(final)
        raise TimeoutError("Reviewer wall-clock budget exhausted")
