"""MCP registration for active perception tools."""

from contextlib import redirect_stdout
from typing import Annotated
from pydantic import Field
import sys
from mcp.types import TextContent, ImageContent
from ..contracts import BoxHint, TargetViewRequest
from ..settings import LocalizedTargetViewSettings


def register_tools(server, active, lock):
    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def view_localized_target(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        steep_view: bool = False,
        low_front_view: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Move the wrist camera toward an object localized from current RGB-D.

        Required target_hints select the object; target_prompt is a label. It needs usable target depth
        in at least one configured source camera.
        Plan one camera motion with configured view distances and angles. Keep the current
        gripper command when no object is remembered; otherwise maintain closing.
        Set steep_view to seek a top view past an opaque rim or wall.
        Set low_front_view to look under a shelf or a raised door.
        Return final RGB from the final cached observation.
        """
        request = dict(
            target_prompt=target_prompt,
            target_hints=target_hints,
            steep_view=steep_view,
            low_front_view=low_front_view,
        )
        with lock, redirect_stdout(sys.stderr):
            from .view_localized_target import view_localized_target as execute

            return active().run(
                "view_localized_target",
                request,
                execute,
                request_model=TargetViewRequest,
                settings_model=LocalizedTargetViewSettings,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def clear_external_view(target_hint: BoxHint) -> list[TextContent | ImageContent]:
        """Expose a region in a fixed external camera while holding an object.

        Box the region of interest in the external image, including its occluded part.
        The closed gripper translates aside on a collision-checked track while maintaining
        wrist attitude. Use when an arm or held object obscures a destination in that camera.
        """
        from ..contracts import FixedCameraViewRequest
        from ..settings import ActionSettings
        from .clear_external_view import clear_external_view as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run("clear_external_view", dict(target_hint=target_hint), execute,
                                request_model=FixedCameraViewRequest, settings_model=ActionSettings)
