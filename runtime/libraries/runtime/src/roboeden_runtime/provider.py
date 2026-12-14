"""Non-secret process settings pinned by the public job coordinator."""

import json
import os


def overrides():
    mode = os.getenv("ROBOEDEN_PROVIDER_MODE")
    if mode == "api":
        return {
            "model_provider": "roboeden_api",
            "model_providers.roboeden_api.name": "RoboEden Responses",
            "model_providers.roboeden_api.base_url": os.environ[
                "ROBOEDEN_PROVIDER_URL"
            ],
            "model_providers.roboeden_api.env_key": os.environ[
                "ROBOEDEN_PROVIDER_KEY_NAME"
            ],
            "model_providers.roboeden_api.wire_api": "responses",
            "model_providers.roboeden_api.requires_openai_auth": False,
        }
    url = os.getenv("ROBOEDEN_CODEX_BASE_URL")
    return {"chatgpt_base_url": url} if url and mode == "codex" else {}


def flags():
    return [
        value
        for k, v in overrides().items()
        for value in ("-c", k + "=" + json.dumps(v))
    ]
