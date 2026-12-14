"""Planner-visible human-help example; no scene coordinates in the tool input."""
from contextlib import redirect_stdout
import sys
from mcp.types import TextContent, ImageContent
from ...settings import Settings


def execute(controller, request):
    controller.set_phase("human_assistance")
    # A lost reply must not invite an automatic second intervention.
    controller._outcome_unknown = True
    receipt = controller.client.request_assistance("human_help_apple_to_table")
    controller._execution_receipt = {k: v for k, v in receipt.items() if k != "observation"}
    controller._outcome_unknown = False
    controller.memory.clear("simulated_human_help")
    return dict(status=receipt["status"], execution_kind="simulated_human_help")


def register_tools(server, active, lock):
    @server.tool(structured_output=False, annotations={
        "readOnlyHint": False, "destructiveHint": True, "idempotentHint": False,
    })
    def human_help_apple_to_table() -> list[TextContent | ImageContent]:
        """Human assistance: return the floor apple to the reconstructed table.

        Simulation-only example for a dropped apple outside established robot reach.
        Directly relocates red_apple to a predefined clear tabletop site, without robot
        grasping, motion planning or perception models. This is simulated HUMAN HELP,
        not an autonomous robot skill success. Returns status and current camera images.
        Only this apple/table scene is supported; not a general object relocation tool.
        """
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "human_help_apple_to_table", {}, execute,
                request_model=Settings, settings_model=Settings, initialize_robot=False,
            )
