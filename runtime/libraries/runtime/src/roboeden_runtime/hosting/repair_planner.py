"""Stage 4 bootstrap: inject repair tools without changing the product snapshot."""

import os
import sys
from pathlib import Path

from .evaluation_planner import install_completion_policy, install_discovery_adapter
from .repair_protocol import REPAIR, RUN_REPAIRED

MODEL_CONNECTION_ENV = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)


def repair_mcp_environment(settings, settings_path):
    # Codex does not pass these through to stdio MCP servers by default.
    # Use names, not values: the product persists the MCP configuration.
    names = MODEL_CONNECTION_ENV
    if os.environ.get("ROBOEDEN_POOL_ATTEMPT"):
        names = (*names, "ROBOEDEN_POOL_ATTEMPT")
    if "provider" in settings:
        names = (*names, settings["provider"]["api_key_env"])
    return {
        "env": {"ROBOEDEN_REPAIR_PLANNER_SETTINGS": str(settings_path)},
        "env_vars": list(dict.fromkeys(names)),
    }


PLANNER_INSTRUCTIONS = """
Stage 4 online skill repair is available. First use ordinary skills with fresh
camera boxes. If the same skill stalls after at least two materially different
attempts (before spending actions on further retries), or the catalog clearly
lacks the needed effect, call
request_skill_repair(kind, goal, evidence, skill). Set kind to repeated_failure
and name the failing skill, or capability_gap and omit skill; explain which
alternatives are unsuitable. State one observable target and relevant past
receipts. Do not send an action sequence or retry an action of unknown outcome.

This blocking call gives the repair agent exclusive control. The robot may move
during trials. When it returns, interpret its last receipt exactly like a
normal action receipt, using the last RGB group as current. Don't repeat a
completed effect. A validated replacement is used when you call the original
skill; a new skill is called with run_repaired_skill(name, arguments). If the
repair is blocked, inspect what actually changed. Reopen the same effect only
with new evidence, changed geometry, or a different feasible mechanism; otherwise
work on another unfinished goal if possible. Never infer success from a tool
status alone. No scene reset or simulated relocation is allowed.
"""


def main():
    from agent_generated.task_planner import run as product

    install_discovery_adapter(product)
    original_configuration = product.codex_configuration
    original_prompt = product.load_prompt
    original_run_task = product.run_task

    def configure(settings, session_file, python):
        config = original_configuration(settings, session_file, python)
        prefix = f"mcp_servers.{product.SERVER}."
        config[prefix + "args"] = [
            "-B",
            "-m",
            "roboeden_runtime.hosting.repair_gateway",
            "--session-file",
            str(session_file),
        ]
        public = []
        for name in config[prefix + "enabled_tools"]:
            if name.startswith("human_help_"):
                config.pop(prefix + f"tools.{name}.approval_mode", None)
            else:
                public.append(name)
        config[prefix + "enabled_tools"] = [*public, REPAIR, RUN_REPAIRED]
        for name in (REPAIR, RUN_REPAIRED):
            config[prefix + f"tools.{name}.approval_mode"] = "approve"
        settings_path = (
            Path(sys.argv[sys.argv.index("--config") + 1]).resolve()
            if "--config" in sys.argv
            else Path(product.__file__).with_name("config.toml")
        )
        for key, value in repair_mcp_environment(settings, settings_path).items():
            config[prefix + key] = value
        return config

    def run_task(server, *, host, settings, **kwargs):
        return original_run_task(
            server,
            host=host,
            settings={**settings, "allow_assistance": False},
            **kwargs,
        )

    product.codex_configuration = configure
    product.load_prompt = lambda: (
        original_prompt() + "\n\n" + PLANNER_INSTRUCTIONS.strip() + "\n"
    )
    install_completion_policy(product)
    product.run_task = run_task
    # Ensure this wrapper cannot be used to attach repair to an ordinary run.
    if not os.environ.get("ROBOEDEN_TRACED_PLANNER"):
        raise ValueError("Start repair-enabled planners through the Stage 4 launcher")
    raise SystemExit(product.main())


if __name__ == "__main__":
    main()
