"""MCP registration for manipulation tools."""

from contextlib import redirect_stdout
from typing import Annotated
from pydantic import Field
import sys
from mcp.types import TextContent, ImageContent
from ..contracts import BoxHint, PlaceRequest, VerticalGraspRequest
from ..settings import HorizontalSurfacePlaceSettings, VerticalLiftGraspSettings


def register_tools(server, active, lock):
    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def grasp_with_vertical_lift(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        contact_hints: tuple[BoxHint, ...] = (),
        process_boundary: bool = False,
        support_hint: BoxHint | None = None,
        grasp_raise_m: Annotated[float, Field(ge=0, le=0.016)] = 0.0,
    ) -> list[TextContent | ImageContent]:
        """Grasp a depth-localized object and lift away from its support.

        This is a basic grasp example. Design a different action skill when the task has additional grasp requirements.

        Grasp orientation may be oblique; the straight lift keeps wrist orientation and may tilt up to 15 degrees from world up.
        Required target_hints select the complete object in current images; target_prompt is a label.
        Geometry comes from boxed depth, support removal and clustering.
        contact_hints restrict candidate contacts without shrinking full object geometry.
        To separate a shallow object from a dish, box an exposed patch of its
        support surface with support_hint. The patch needs its own usable depth.
        grasp_raise_m checks a grip higher on the same observed object.
        process_boundary requests Ready only under the explicit-boundary policy.
        Plan approach, close and lift together, then execute once. Completion reports execution,
        not confirmed holding; use the returned RGB to judge the result.
        """
        request = dict(
            target_prompt=target_prompt,
            target_hints=target_hints,
            contact_hints=contact_hints,
            support_hint=support_hint,
            grasp_raise_m=grasp_raise_m,
        )
        with lock, redirect_stdout(sys.stderr):
            from .grasp_with_vertical_lift import grasp_with_vertical_lift as execute

            return active().run(
                "grasp_with_vertical_lift",
                request,
                execute,
                request_model=VerticalGraspRequest,
                settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def grasp_upright_round_rim(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Lift an upright round bowl or cup by pinching its rim from above.

        Box the whole vessel. This uses observed upper contour geometry to
        position the fingertips on opposite sides of one wall.
        """
        from .grasp_with_vertical_lift import grasp_upright_round_rim as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "grasp_upright_round_rim", dict(target_prompt=target_prompt, target_hints=target_hints),
                execute, request_model=VerticalGraspRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_on_horizontal_surface(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
        center_on_support: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Place a held object on a flat tabletop only. Design a different action for any other situation.

        Box the allowed tabletop area in destination_hints; destination is only a label.
        For centered placement, box the whole support. The estimated bottom releases
        20 mm above the tabletop. Leave room for descent and empty-gripper retreat.
        Check the returned images: motion completion does not prove stable placement.
        process_boundary requests the host's configured end-of-process return.
        """
        request = dict(destination=destination, destination_hints=destination_hints,
                       center_on_support=center_on_support)
        with lock, redirect_stdout(sys.stderr):
            from .place_on_horizontal_surface import place_on_horizontal_surface as execute

            return active().run(
                "place_on_horizontal_surface",
                request,
                execute,
                request_model=PlaceRequest,
                settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def nest_held_bowl(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Nest a held tapered round cup or bowl base-first inside another upright cup or bowl.

        Box the whole receiving vessel. The gripper must already hold the inner vessel by its rim.
        The skill centers its base in the opening, releases it, and withdraws.
        """
        from .place_on_horizontal_surface import nest_held_bowl as execute
        from ..settings import NestingSettings

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "nest_held_bowl", dict(destination=destination, destination_hints=destination_hints),
                execute, request_model=PlaceRequest, settings_model=NestingSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_in_open_container(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Release a held object inside an upright round bowl or similar open container.

        Box the entire opening in the current RGB. Depth establishes the circular rim,
        free interior region and clearance for the held object. Plan transit, controlled
        release above the opening and empty-hand withdrawal. Inspect the final images
        for stable containment of this object and all earlier contents.
        """
        with lock, redirect_stdout(sys.stderr):
            from .place_on_horizontal_surface import plan_and_execute_place

            def execute(controller, request):
                return plan_and_execute_place(controller, request, container=True)

            return active().run(
                "place_in_open_container",
                dict(destination=destination, destination_hints=destination_hints),
                execute,
                request_model=PlaceRequest,
                settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_dish_in_open_bin(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
        reserve_space: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Place a rim-held round cup, bowl or dish upright into an open rectangular basket or bin, release, and withdraw.

        Box the whole receiving bin, including its upper rim. The skill uses observed interior clearance. Set reserve_space to leave room for a second stack. Inspect wrist images after withdrawal.
        """
        from .place_on_horizontal_surface import place_dish_in_open_bin as execute
        from ..settings import NestingSettings

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "place_dish_in_open_bin", dict(destination=destination, destination_hints=destination_hints, reserve_space=reserve_space),
                execute, request_model=PlaceRequest, settings_model=NestingSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def right_bowl_in_open_bin(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
        reserve_space: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Reorient a tilted, held tapered bowl mouth-up, then lower it into an open rectangular bin, release, and withdraw.

        Box the whole receiving bin, including its upper rim. Set reserve_space to place at one end when packing multiple stacks. Requires the held bowl geometry from its grasp.
        """
        from .place_on_horizontal_surface import right_bowl_in_open_bin as execute
        from ..settings import NestingSettings

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "right_bowl_in_open_bin", dict(destination=destination, destination_hints=destination_hints, reserve_space=reserve_space),
                execute, request_model=PlaceRequest, settings_model=NestingSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_held_object_in_open_bin(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
        reserve_space: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Release a held object within the observed opening of a rectangular bin or basket.

        Box the full bin. Keeps the object's current tilt and selects a site using its observed footprint and the visible contents.
        """
        from .place_on_horizontal_surface import place_held_object_in_open_bin as execute
        from ..settings import NestingSettings

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "place_held_object_in_open_bin", dict(destination=destination, destination_hints=destination_hints, reserve_space=reserve_space),
                execute, request_model=PlaceRequest, settings_model=NestingSettings,
                process_boundary=process_boundary,
            )
