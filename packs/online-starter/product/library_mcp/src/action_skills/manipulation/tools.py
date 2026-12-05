"""MCP registration for manipulation tools."""

from contextlib import redirect_stdout
from typing import Annotated
from pydantic import Field
import sys
from mcp.types import TextContent, ImageContent
from ..contracts import BoxHint, TargetRequest, PlaceRequest
from ..settings import VerticalLiftGraspSettings, HorizontalSurfacePlaceSettings, MugRimGraspSettings


def register_tools(server, active, lock):
    from .human_assistance.tools import register_tools as register_human_assistance

    register_human_assistance(server, active, lock)
    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def grasp_mug_rim_with_vertical_lift(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
    ) -> list[TextContent | ImageContent]:
        """Pinch an upright open mug wall with one finger inside and one outside.

        Approach from above with deliberate wall insertion, close, then lift.
        Requires visible rim/wall geometry, an accessible cavity, and overhead
        clearance. Include the entire mug and handle in image hints for payload
        geometry. Completion is motion status, not secure holding confirmation.
        """
        with lock, redirect_stdout(sys.stderr):
            from .grasp_mug_rim_with_vertical_lift import grasp_mug_rim_with_vertical_lift as execute
            return active().run(
                "grasp_mug_rim_with_vertical_lift",
                dict(target_prompt=target_prompt, target_hints=target_hints),
                execute, request_model=TargetRequest, settings_model=MugRimGraspSettings,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def grasp_with_vertical_lift(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
    ) -> list[TextContent | ImageContent]:
        """Grasp a depth-localized object and lift vertically away from its support.

        Grasp orientation may be oblique; the exit is straight upward, requiring space above.
        Required target_hints select the complete object in current images; target_prompt is a label.
        Geometry comes from boxed depth, support removal and clustering.
        Plan approach, close and lift together, then execute once. Completion reports execution,
        not confirmed holding; use the returned RGB to judge the result.
        """
        request = dict(
            target_prompt=target_prompt,
            target_hints=target_hints,
        )
        with lock, redirect_stdout(sys.stderr):
            from .grasp_with_vertical_lift import grasp_with_vertical_lift as execute

            return active().run(
                "grasp_with_vertical_lift",
                request,
                execute,
                request_model=TargetRequest,
                settings_model=VerticalLiftGraspSettings,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_on_horizontal_surface(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
    ) -> list[TextContent | ImageContent]:
        """Lower the currently held object onto a near-horizontal support, release, and retreat upward.

        Use a surface accessible by descent from above, with space for upward empty-gripper exit.
        Uses the current gripper-held estimate; no object name is required.
        Required destination_hints bound the allowed support region in current images.
        destination is an optional label, not a localization source. Local depth clustering
        refines held geometry when usable; missing or ambiguous held depth retains the
        grasp-time depth cluster propagated with the current gripper pose.
        Holding is an estimate, not confirmed by this interface.
        Plan all segments before one
        execution; returned RGB, not execution status alone, shows the placement result.
        """
        request = dict(
            destination=destination,
            destination_hints=destination_hints,
        )
        with lock, redirect_stdout(sys.stderr):
            from .place_on_horizontal_surface import place_on_horizontal_surface as execute

            return active().run(
                "place_on_horizontal_surface",
                request,
                execute,
                request_model=PlaceRequest,
                settings_model=HorizontalSurfacePlaceSettings,
            )
