"""Isolated activation of saved online skills through the unmodified Stage 3 controller."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from functools import lru_cache
from typing import Literal

from mcp.types import ImageContent, TextContent
from pydantic import BaseModel

from . import server as product
from .settings import TargetActionSettings


class ObserveRequest(BaseModel):
    pass


class OnlineRequest(BaseModel):
    name: str
    revision: str
    arguments: dict


def register_online_tools(server, active):

    @server.tool(structured_output=False)
    def observe_current() -> list[TextContent | ImageContent]:
        """Read fresh robot-camera RGB without moving the robot."""
        with redirect_stdout(sys.stderr):
            return active().run(
                "observe_current",
                {},
                lambda _c, _r: {"status": "completed"},
                request_model=ObserveRequest,
                settings_model=TargetActionSettings,
                initialize_robot=False,
            )

    @server.tool(structured_output=False)
    def execute_online_source(
        name: str,
        revision: str,
        source: str,
        category: Literal["manipulation", "active_perception"],
        arguments: dict,
    ) -> list[TextContent | ImageContent]:
        """Private worker endpoint; invoked only by the trusted online gateway."""
        module = f"action_skills.{category}.online_{name}"
        filename = f"online_{name}-{revision}.py"
        diagnostic = {}

        def execute(controller, request):
            # Load inside the normal receipt/log boundary, after the fresh observation read.
            namespace = {"__name__": module, "__package__": f"action_skills.{category}"}
            controller.set_phase("online_skill")
            try:
                exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - sandboxed skill worker
                result = namespace["run"](controller, request.arguments)
                if not isinstance(result, dict) or result.get("status") not in (
                    "completed",
                    "not_executed",
                    "failed",
                    "partial",
                ):
                    raise ValueError(
                        "run(controller, request) must return a Stage 3 status dict"
                    )
                if result.get("reason"):
                    diagnostic["skill_reason"] = str(result["reason"])[:500]
                return result
            except Exception as error:
                frames = [
                    frame
                    for frame in traceback.extract_tb(error.__traceback__)
                    if frame.filename == filename
                ]
                diagnostic.update(
                    error_type=type(error).__name__, detail=str(error)[:500]
                )
                if frames:
                    diagnostic["source_line"] = frames[-1].lineno
                raise

        # Preserve the controller's existing category trigger for automatic return.
        execute.__module__ = module
        with redirect_stdout(sys.stderr):
            reply = active().run(
                f"online_{name}",
                {"name": name, "revision": revision, "arguments": arguments},
                execute,
                request_model=OnlineRequest,
                settings_model=TargetActionSettings,
            )
        if diagnostic:
            reply.insert(
                1,
                TextContent(
                    type="text", text=json.dumps({"online_diagnostic": diagnostic})
                ),
            )
        return reply

    return server


def online_registry(server_type, factory, seed_registry=product.registry):
    active = lru_cache(maxsize=1)(factory)
    return register_online_tools(seed_registry(server_type, active), active)


def online_worker(peer, factory):
    # The spawned deadline worker must dispatch both seed and authored skills.
    # Only its instrumented controller can receive a trajectory submission grant.
    from .deadline import worker
    product.registry = online_registry
    worker(peer, factory)


def create_server(controller_factory, *, deadline=None, create_product=product.create_server):
    from .deadline import DeadlineDispatcher
    from .timed_controller import record_wait_timeout, timeout_views
    observer = lru_cache(maxsize=1)(controller_factory)
    if deadline is None:
        deadline = DeadlineDispatcher(controller_factory, lambda: timeout_views(observer()),
            target=online_worker, on_wait_timeout=lambda name, args, views:
            record_wait_timeout(observer(), name, args, views))
    return register_online_tools(create_product(controller_factory, deadline=deadline), observer)


def bounded_host_controller(args, factory=product.host_controller):
    from .command_bounds import install
    return install(factory(args))


def main():
    product.host_controller = bounded_host_controller
    product.create_server = create_server
    product.main()


if __name__ == "__main__":
    main()
