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
    def pull_sliding_handle(
        handle_hint: BoxHint,
        front_hint: BoxHint,
        travel_m: Annotated[float, Field(gt=0, le=0.30)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Open a horizontal drawer by pinching its protruding upright handle, pulling, and releasing.

        In the current RGB images tightly box the handle stem, and separately box a broad
        flat patch of the sliding drawer front beside the handle (avoid cabinet or table).
        Specify travel in metres from the expected joint stroke. The gripper retreats open.
        Inspect the resulting drawer opening in the returned images.
        """
        from ..contracts import SlidingHandleRequest
        from ..settings import ActionSettings
        from .pull_sliding_handle import pull_sliding_handle as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "pull_sliding_handle",
                dict(handle_hint=handle_hint, front_hint=front_hint, travel_m=travel_m),
                execute, request_model=SlidingHandleRequest, settings_model=ActionSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_in_open_container(
        opening_hint: BoxHint,
        rim_hint: BoxHint,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Release a held item through an exposed top opening of a shallow container.

        Box the whole accessible mouth including visible inner floor and walls, bounded by the
        rim and any overhang. Separately box a small patch of the top rim to estimate height.
        Choose a view that shows the exposed mouth. The skill checks the object's footprint,
        plans the release and open-gripper retreat, then returns images for checking contents.
        """
        from ..contracts import ContainerPlaceRequest
        from .place_in_open_container import place_in_open_container as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run("place_in_open_container",
                dict(opening_hint=opening_hint, rim_hint=rim_hint), execute,
                request_model=ContainerPlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary)

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def stack_held_dish(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Lay a held shallow dish flat on another dish and release it.

        Box the complete visible top dish of the destination stack. The middle
        of that box must contain its supporting surface. The held dish may
        start upright or tilted. Inspect the resulting stack after return.
        """
        from .place_on_horizontal_surface import stack_held_dish as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "stack_held_dish", dict(destination=destination, destination_hints=destination_hints),
                execute, request_model=PlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def pull_horizontal_handle(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
    ) -> list[TextContent | ImageContent]:
        """Pull a horizontal sliding tray or drawer toward the robot by its projecting bar handle.

        Box the exposed straight grip bar, excluding its brackets and nearby parallel trim.
        Uses the bar's long axis and horizontal perpendicular to plan a pinch, outward slide,
        release and withdrawal. Inspect returned RGB for actual travel and payload access.
        """
        from ..contracts import TargetRequest
        from .pull_horizontal_handle import pull_horizontal_handle as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "pull_horizontal_handle", dict(target_prompt=target_prompt, target_hints=target_hints),
                execute, request_model=TargetRequest, settings_model=VerticalLiftGraspSettings,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def nest_held_bowl(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
    ) -> list[TextContent | ImageContent]:
        """Nest a held, open tapered bowl in an upright receiving bowl.

        Box the receiving bowl including the complete visible mouth. In a stack select
        the uppermost receiving bowl. Align the circular rims, release the held bowl
        centered above the opening, then withdraw. Check the returned view for containment.
        """
        from .place_on_horizontal_surface import nest_held_bowl as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "nest_held_bowl", dict(destination=destination, destination_hints=destination_hints),
                execute, request_model=PlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_on_plate(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Serve a held item at the center of a shallow plate on the table.

        Box the visible plate interior with the box entirely within its rim.
        The fitted support must contain the held footprint. Verify release in returned RGB.
        """
        from .place_on_horizontal_surface import place_on_horizontal_surface as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "place_on_plate",
                dict(destination=destination, destination_hints=destination_hints, center_on_support=True),
                execute, request_model=PlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def push_horizontal_handle(
        handle_hint: BoxHint, moving_front_hint: BoxHint, fixed_front_hint: BoxHint,
    ) -> list[TextContent | ImageContent]:
        """Push an extended tray inward until its front aligns with the fixed rack front.

        Box the projecting transverse grip bar in handle_hint. In moving_front_hint box
        a small solid patch on the sliding tray's front rim behind the grip. In
        fixed_front_hint box a small patch on the stationary upper front rail directly
        above the tray's closed front. Each hint can use a different camera. The hand
        presses the handle from outside, then withdraws. Check final contents and closure.
        """
        from ..contracts import PushHandleRequest
        from ..settings import TargetActionSettings
        from .push_horizontal_handle import push_horizontal_handle as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run("push_horizontal_handle",
                dict(handle_hint=handle_hint, moving_front_hint=moving_front_hint,
                     fixed_front_hint=fixed_front_hint),
                execute, request_model=PushHandleRequest, settings_model=TargetActionSettings)

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def push_sliding_handle(
        handle_hint: BoxHint,
        front_hint: BoxHint,
        drawer_hint: BoxHint,
        travel_m: Annotated[float, Field(gt=0, le=0.30)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Close an open horizontal drawer by pressing its upright handle with the fingertips and withdrawing.

        Box the protruding grip stem, a flat patch of the front panel, and the exposed
        moving drawer (including front and handle). Supply its observed extension in metres.
        """
        from ..contracts import ClosingHandleRequest
        from ..settings import ActionSettings
        from .pull_sliding_handle import push_sliding_handle as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "push_sliding_handle",
                dict(handle_hint=handle_hint, front_hint=front_hint, drawer_hint=drawer_hint,
                     travel_m=travel_m),
                execute, request_model=ClosingHandleRequest, settings_model=ActionSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def turn_rotary_dial(
        dial_hint: BoxHint,
        panel_hint: BoxHint,
        angle_deg: Annotated[float, Field(ge=-120, le=120)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Pinch a protruding circular dial on a vertical panel, rotate it, release, and withdraw.

        Box the circular knob and separately box a flat patch of its fixed panel beside it.
        Supply signed rotation in degrees as viewed from in front (positive counterclockwise).
        For a timer, use a visible marked interval from the observed start position.
        """
        from ..contracts import DialTurnRequest
        from ..settings import ActionSettings
        from .turn_rotary_dial import turn_rotary_dial as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run("turn_rotary_dial",
                dict(dial_hint=dial_hint, panel_hint=panel_hint, angle_deg=angle_deg),
                execute, request_model=DialTurnRequest, settings_model=ActionSettings,
                process_boundary=process_boundary)

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def seat_plate_in_rack(
        first_divider_hint: BoxHint,
        second_divider_hint: BoxHint,
        rail_hint: BoxHint,
    ) -> list[TextContent | ImageContent]:
        """Turn a rim-held plate upright, lower it between adjacent rack dividers, release and withdraw.

        Select an empty slot. Tightly box the midpoint of the upper crossbar on
        each of its two bounding dividers. Box a short segment of the supporting
        rail below the slot, between the dividers. Each small box should cover
        the rod surface. Inspect the plate in the slot after withdrawal.
        """
        from ..contracts import RackPlaceRequest
        from .seat_plate_in_rack import seat_plate_in_rack as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "seat_plate_in_rack",
                dict(first_divider_hint=first_divider_hint, second_divider_hint=second_divider_hint,
                     rail_hint=rail_hint),
                execute, request_model=RackPlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
            )
