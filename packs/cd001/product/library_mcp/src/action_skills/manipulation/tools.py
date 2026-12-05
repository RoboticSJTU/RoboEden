"""MCP registration for manipulation tools."""

from contextlib import redirect_stdout
from typing import Annotated
from pydantic import Field
import sys
from mcp.types import TextContent, ImageContent
from ..contracts import BoxHint, PlaceRequest, VerticalGraspRequest
from ..settings import HorizontalSurfacePlaceSettings, VerticalLiftGraspSettings


def register_tools(server, active, lock):
    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def grasp_loop_rim(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Lift a flat tape roll or rigid ring by a short section of its circular rim.
        Box the whole isolated ring, including its aperture. Preserves the loop for threading."""
        from .grasp_loop_rim import grasp_loop_rim
        with lock, redirect_stdout(sys.stderr):
            return active().run("grasp_loop_rim", dict(target_prompt=target_prompt, target_hints=target_hints),
                grasp_loop_rim, request_model=VerticalGraspRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary)

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_on_shelf(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        held_object_hints: tuple[BoxHint, ...] = (),
        process_boundary: bool = False,
        clear_sliding_door: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Place a held object inside an open shelf facing the robot, then withdraw outward.
        Box the visible horizontal support available to the object, including enough space for
        its footprint. Select a free part of the shelf if an earlier object should stay in place.
        Set clear_sliding_door when a sliding panel must pass across the shelf after placement.
        Include interior floor with room for the whole load to settle behind the panel.
        For an elongated object that has rotated in the fingers, box its entire visible body
        in held_object_hints to remeasure its attitude before placing.
        """
        from ..contracts import ShelfPlaceRequest
        from .place_on_shelf import place_on_shelf as execute

        request = dict(destination=destination, destination_hints=destination_hints,
                       held_object_hints=held_object_hints, clear_sliding_door=clear_sliding_door)
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "place_on_shelf", request, execute,
                request_model=ShelfPlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def grasp_and_extract_from_shelf(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        contact_hints: tuple[BoxHint, ...] = (),
        support_hint: BoxHint | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Grasp an object on an open shelf facing the robot and pull it clear of the shelf.

        Box the whole object in target_hints. Optionally box its grippable area in contact_hints
        and nearby shelf support in support_hint. The path keeps the payload low during withdrawal.
        Check the final observation for a held object and a vacated shelf.
        """
        from .grasp_and_extract_from_shelf import grasp_and_extract_from_shelf as execute

        request = dict(target_prompt=target_prompt, target_hints=target_hints,
                       contact_hints=contact_hints, support_hint=support_hint)
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "grasp_and_extract_from_shelf", request, execute,
                request_model=VerticalGraspRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary,
            )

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
        lateral_approach: bool = False,
        grasp_raise_m: Annotated[float, Field(ge=0, le=0.016)] = 0.0,
    ) -> list[TextContent | ImageContent]:
        """Grasp a depth-localized object and lift away from its support.

        This is a basic grasp example. Design a different action skill when the task has additional grasp requirements.

        Grasp orientation may be oblique; the straight lift keeps wrist orientation and may tilt up to 15 degrees from world up.
        For an upright elongated object that must enter a low-clearance shelf, select lateral_approach
        and box a straight band that fits the open fingers in contact_hints. A body band near the
        balance point limits swing during return. Use a neck band when the task calls for neck contact.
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
            lateral_approach=lateral_approach,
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

    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def grasp_loop_by_band(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        support_hint: BoxHint | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Lift a flat, freestanding rigid loop by pinching one band wall, leaving its hole open.
        Use for a watch strap or tape roll when the aperture matters for the next action.
        Box the full loop and optionally a patch of the support alongside it.
        """
        from .grasp_with_vertical_lift import grasp_loop_by_band as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "grasp_loop_by_band", dict(target_prompt=target_prompt, target_hints=target_hints,
                                          support_hint=support_hint),
                execute,
                request_model=VerticalGraspRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary,
            )

    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def hang_loop_on_hook(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Lower the aperture of a held rigid loop over one exposed upturned hook and release.

        Box the selected free branch, including its level shaft, bend and tip, excluding the trunk.
        The current grasp should leave the aperture open. Plans loaded transit, threading,
        release and withdrawal. Inspect final images for stable hanging.
        """
        from .hang_loop_on_hook import hang_loop_on_hook as execute
        from ..settings import ActionSettings
        with lock, redirect_stdout(sys.stderr):
            return active().run("hang_loop_on_hook", dict(destination_hints=destination_hints),
                execute, request_model=PlaceRequest, settings_model=ActionSettings,
                process_boundary=process_boundary)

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
    def stack_round_object(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Stack a held round, flat object on a horizontal roll or disk of similar diameter.
        
        Box the full receiving roll or disk in a current view. Centers the payload and
        checks observed bearing around its base before release and retreat. Inspect
        the returned images to verify the stack.
        """
        from .place_on_horizontal_surface import stack_round_object as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "stack_round_object",
                dict(destination_hints=destination_hints, destination=destination, center_on_support=True),
                execute, request_model=PlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def pull_drawer_open(target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Open a closed small horizontal drawer by pinching its protruding knob.

        Box the knob tightly in a current image. The front plane is estimated
        from nearby depth. Designed for tabletop drawers with about 12 cm of
        rail travel. Approach, pull, release and withdraw in one trajectory.
        Inspect the final images for drawer opening and available space.
        """
        from ..contracts import TargetRequest
        from .pull_drawer_open import pull_drawer_open as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run("pull_drawer_open",
                dict(target_prompt=target_prompt, target_hints=target_hints), execute,
                request_model=TargetRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary)

    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def place_in_open_drawer(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        knob_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Place a held flat or loop-shaped object in an open tabletop drawer.

        Box a visible patch of bare inner floor at the desired free site (side or center) in
        destination_hints. Box the protruding knob of that drawer in knob_hints.
        Designed for small drawers about 17 cm wide exposing 11 cm of floor.
        The object is reoriented and lowered, then released before withdrawal.
        """
        from ..contracts import DrawerPlacementRequest
        from .place_in_open_drawer import place_in_open_drawer as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run("place_in_open_drawer",
                dict(destination_hints=destination_hints, knob_hints=knob_hints), execute,
                request_model=DrawerPlacementRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary)


    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def push_drawer_closed(target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Close a fully open small horizontal drawer by pushing its protruding knob.

        Box the knob on the front of the extended drawer. The gripper secures
        it, presses in along the rail, releases and withdraws. Suitable for
        tabletop drawers with about 12 cm full travel and items inside the tray.
        Inspect the returned drawer front for closure and any protruding item.
        """
        from ..contracts import TargetRequest
        from .pull_drawer_open import push_drawer_closed as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run("push_drawer_closed",
                dict(target_prompt=target_prompt, target_hints=target_hints), execute,
                request_model=TargetRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary)

    @server.tool(structured_output=False,
                 annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def place_on_open_shelf(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Place a held small item on a free patch inside a front-opening shelf.

        Box visible horizontal floor near the desired resting site in a view looking
        into the opening. Exclude the front lip, surrounding walls and existing items.
        The skill inserts the payload under the overhead panel, opens the fingers
        and withdraws through the opening. Verify support and previous contents in RGB.
        """
        from .place_on_open_shelf import place_on_open_shelf as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run("place_on_open_shelf", dict(destination_hints=destination_hints),
                                execute, request_model=PlaceRequest,
                                settings_model=HorizontalSurfacePlaceSettings,
                                process_boundary=process_boundary)

    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def slide_cabinet_door_right(target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        panel_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Grip a tabletop cabinet's vertical handle, slide the panel fully right, release and withdraw.

        Box the protruding middle bar in target_hints and the entire moving panel in panel_hints.
        Use on a left-covered two-compartment cabinet whose panel travels one panel width. Verify the left tall opening is exposed.
        """
        from ..contracts import SlidingPanelRequest
        from .slide_cabinet_door import slide_cabinet_door_right as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run("slide_cabinet_door_right",
                dict(target_prompt=target_prompt, target_hints=target_hints, panel_hints=panel_hints), execute,
                request_model=SlidingPanelRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary)

    @server.tool(structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def slide_cabinet_door_left(target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        panel_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Grip a tabletop cabinet's vertical handle, slide the panel fully left, release and withdraw.

        Box the protruding middle bar in target_hints and the entire moving panel in panel_hints.
        Use on a two-compartment cabinet with its left bay exposed. The upper rail sets the left stop. Verify the tall compartment is covered.
        """
        from ..contracts import SlidingPanelRequest
        from .slide_cabinet_door import slide_cabinet_door_left as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run("slide_cabinet_door_left",
                dict(target_prompt=target_prompt, target_hints=target_hints, panel_hints=panel_hints), execute,
                request_model=SlidingPanelRequest, settings_model=VerticalLiftGraspSettings,
                process_boundary=process_boundary)

