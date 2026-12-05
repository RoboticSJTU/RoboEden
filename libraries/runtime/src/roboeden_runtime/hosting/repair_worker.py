"""Run a revision only in the isolated product worker, through SkillController."""

import importlib
import inspect
import os
import sys
from contextlib import redirect_stdout
from contextvars import ContextVar
from functools import lru_cache, wraps
from typing import Literal

from mcp.types import ImageContent, TextContent
from pydantic import BaseModel

from .repair_protocol import INTERNAL, OBSERVE

ALLOWED_STATUS = {"completed", "not_executed", "failed", "partial"}


class ObserveRequest(BaseModel):
    pass


class NewRequest(BaseModel):
    arguments: dict


def replacement(source, filename, module, original=None):
    """Bind the category to the original callback, never to an agent argument."""
    namespace = dict(vars(sys.modules[original.__module__])) if original else {}
    namespace.update(__name__=module, __package__=module.rpartition(".")[0])

    def execute(controller, request):
        exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - isolated worker only.
        result = namespace["run"](
            controller, request if original else request.arguments
        )
        if not isinstance(result, dict) or result.get("status") not in ALLOWED_STATUS:
            raise ValueError("Candidate must return a controller status dict")
        return result

    execute.__module__ = module
    return execute


# Codes seen in real Stage 4 no-motion receipts. Never forward raw diagnostics,
# exception text or private geometry as planner input.
_PUBLIC_DECLINES = {
    "obstructed_slide_corridor": "The observed sliding corridor is obstructed.",
    "corridor_survey": "The skill surveyed the sliding corridor without moving.",
    "no_oblique_rim_path": "No complete oblique rim grasp-and-lift path was found.",
    "no_connected_drawer_insertion": "No connected path into the drawer was found.",
    "no_connected_slide": "No connected sliding path was found.",
    "keyboard_sweep_obstructed": "The observed keyboard sweep is obstructed.",
    "no_clear_supported_rotation_to_landing_patch": "No clear supported rotation to the landing patch was found.",
    "missing_top_depth": "The selected top surface has insufficient depth.",
    "moving_front_unobserved": "The moving front was not observed.",
    "front_or_roof_unconfirmed": "The front or top surface could not be confirmed.",
    "moving_front_top_unobserved": "The top of the moving front was not observed.",
    "no_path": "No feasible path was found.",
}


def install_decline_feedback(product):
    """Correct no-motion explanations in this worker, not the frozen release."""
    original = product.explanation
    if getattr(original, "_stage4_decline_feedback", False):
        return

    @wraps(original)
    def explain(result, phase):
        if result.get("status") == "not_executed" and not result.get("error_type"):
            reason = result.get("reason")
            if isinstance(reason, str) and reason in _PUBLIC_DECLINES:
                return f"{_PUBLIC_DECLINES[reason]} No action was executed."
            # A skill may decline normally without setting its own phase. The
            # controller's last phase is then still "initialize", not an exception.
            if phase == "initialize" and (not isinstance(reason, str) or
                    (reason not in product.REASONS and reason != "automatic_return_incomplete"
                     and not reason.startswith("No held-object estimate"))):
                return "The skill returned without executing an action; no more specific public cause is available."
        return original(result, phase)

    explain._stage4_decline_feedback = True
    product.explanation = explain


def extend_server(create_product, controller_factory):
    from action_skills import feedback
    from action_skills.settings import ActionSettings

    install_decline_feedback(feedback)

    active = lru_cache(maxsize=1)(controller_factory)
    candidate = ContextVar("stage4_candidate", default=None)

    class ControllerProxy:
        def __getattr__(self, name):
            return getattr(active(), name)

        def run(self, action, request, function, **kwargs):
            selected = candidate.get()
            if selected is not None:
                name, revision, source = selected
                # The tool wrapper keeps its typed contract, settings and boundary flags.
                function = replacement(
                    source, f"{name}-{revision}.py", function.__module__, function
                )
            return active().run(action, request, function, **kwargs)

        def __call__(self):
            return self

    server = create_product(ControllerProxy())

    @server.tool(name=OBSERVE, structured_output=False)
    def observe_current() -> list[TextContent | ImageContent]:
        with redirect_stdout(sys.stderr):
            return active().run(
                "observe_current",
                {},
                lambda _c, _r: {"status": "completed"},
                request_model=ObserveRequest,
                settings_model=ActionSettings,
                initialize_robot=False,
            )

    @server.tool(name=INTERNAL, structured_output=False)
    async def execute_candidate(
        name: str,
        revision: str,
        source: str,
        mode: Literal["replace", "new"],
        arguments: dict,
    ) -> list[TextContent | ImageContent]:
        """Internal entry; the trusted gateway verifies the revision and admits the call."""
        if mode == "replace":
            if name in {INTERNAL, OBSERVE} or name.startswith("human_help_"):
                raise ValueError("Not a repairable action")
            token = candidate.set((name, revision, source))
            try:
                return await server.call_tool(name, arguments)
            finally:
                candidate.reset(token)
        module = f"action_skills.manipulation.stage4_{name}"

        def execute(controller, request):
            return replacement(source, f"{name}-{revision}.py", module)(
                controller, request
            )

        execute.__module__ = module
        with redirect_stdout(sys.stderr):
            return active().run(
                name,
                {"arguments": arguments},
                execute,
                request_model=NewRequest,
                settings_model=ActionSettings,
            )

    return server


def deadline_worker(peer, factory):
    """Register the repair tools where the product deadline worker actually dispatches."""
    from action_skills import server as product
    from action_skills.deadline import worker

    stock_registry = product.registry

    def registry(server_type, active):
        return extend_server(lambda proxy: stock_registry(server_type, proxy), active)

    product.registry = registry
    worker(peer, factory)


def repair_server(create_product, factory):
    if "deadline" not in inspect.signature(create_product).parameters:
        return extend_server(create_product, factory)
    # The outer MCP only needs schemas. Keep the original pickleable controller
    # factory in the spawned worker; local proxies/closures cannot cross spawn.
    server = create_product(factory)
    extend_server(lambda _proxy: server, factory)
    server.deadline.target = deadline_worker
    return server


def main():
    module_name = os.environ["ROBOEDEN_REPAIR_APPLICATION"]
    product = importlib.import_module(module_name)
    create_product = product.create_server
    product.create_server = lambda factory: repair_server(create_product, factory)
    product.main()


if __name__ == "__main__":
    main()
