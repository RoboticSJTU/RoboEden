import json
from pathlib import Path

from stages.task_development.agent_generated.development_validation import chatgpt_acceptance
from stages.task_development.agent_generated.development_validation.vlm_acceptance import ImageInput


def review():
    return chatgpt_acceptance.ChatGPTAcceptanceClient().assess(
        [ImageInput("wrist", b"example RGB")],
        {"task": "Place a bowl", "target_state": "Bowl is on plate",
         "conditions": [{"id": "0", "description": "Bowl is supported by the plate"}]},
        observation_id="obs-123", operator_id="E5",
    )


class SuppliedReviewer:
    result = {"verdict": "pass", "summary": "The bowl rests on the plate.",
              "conditions": [{"id": "0", "verdict": "pass", "evidence": "Bowl touches plate"}]}

    def __init__(self, command, *, environment, cwd, stderr):
        assert "OPENAI_API_KEY" not in environment
        assert "OPENAI_BASE_URL" not in environment
        assert not any("mcp_servers" in arg for arg in command)
        self.notifications = iter([
            {"method": "item/completed", "params": {"threadId": "thread", "turnId": "turn",
             "item": {"type": "agentMessage", "text": json.dumps(self.result)}}},
            {"method": "turn/completed", "params": {"threadId": "thread",
             "turn": {"id": "turn", "status": "completed"}}},
        ])

    def request(self, method, params, timeout):
        if method == "initialize":
            return {}
        if method == "account/read":
            return {"account": {"type": "chatgpt"}}
        if method == "thread/start":
            assert params["approvalPolicy"] == "never"
            assert params["sandbox"] == "read-only"
            return {"thread": {"id": "thread"}}
        assert method == "turn/start"
        assert params["threadId"] == "thread"
        assert Path(params["input"][-1]["path"]).read_bytes() == b"example RGB"
        return {"turn": {"id": "turn"}}

    def send(self, message):
        assert message == {"method": "initialized"}

    def receive(self, timeout):
        return next(self.notifications)

    def close(self):
        pass


def test_reviewer_uses_login_and_binds_images_to_verdict(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unused.invalid")
    monkeypatch.setattr(chatgpt_acceptance, "AppServer", SuppliedReviewer)
    receipt = review()
    assert receipt["result"]["verdict"] == "pass"
    assert receipt["request"]["backend"] == "chatgpt_subagent"
    assert receipt["request"]["observation_id"] == "obs-123"
    assert receipt["request"]["thread_id"] == "thread"
    assert receipt["request"]["turn_id"] == "turn"
    assert receipt["request"]["images"][0]["camera"] == "wrist"


def test_reviewer_refuses_api_login_and_never_advances(monkeypatch):
    class ApiLogin(SuppliedReviewer):
        def request(self, method, params, timeout):
            if method == "account/read":
                return {"account": {"type": "apiKey"}}
            assert method == "initialize"
            return super().request(method, params, timeout)

    monkeypatch.setattr(chatgpt_acceptance, "AppServer", ApiLogin)
    receipt = review()
    assert receipt["result"]["verdict"] == "uncertain"
    assert receipt["result"]["error_type"] == "PermissionError"
    assert "thread_id" not in receipt["request"]
