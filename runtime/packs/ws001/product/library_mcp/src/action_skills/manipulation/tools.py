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
        """Place a held object on a flat tabletop or the exposed horizontal floor of an open drawer.

        Box enough visible, clear horizontal support for the complete object footprint. For a drawer, include the exposed floor and exclude the cabinet top. Destination is a label.
        For centered placement, box the whole support. The estimated bottom releases
        20 mm above the tabletop. Leave room for descent and empty-gripper retreat.
        Check the returned images for stable placement after the arm withdraws.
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
    def stack_on_annular_support(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Stack a held tape roll or similar ring flat on another horizontal ring.

        Box the entire uppermost support roll tightly in a current camera image.
        The skill centers the held roll on the observed upper rim, checks contact
        around the hole, releases and withdraws. Inspect final images for support.
        """
        from .place_on_horizontal_surface import stack_on_annular_support as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "stack_on_annular_support",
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
    def place_in_open_container(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination: str | None = None,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Insert a held object end-first and release inside an upright round open container.

        Box the entire visible rim ellipse closely, excluding the handle and body below it.
        Uses current rim depth and the remembered held geometry. Choose this for an object
        that fits through the opening, including a short block or an elongated object.
        For long objects, grasping toward an end leaves the opposite end free.
        Inspect the final images to verify placement after withdrawal.
        """
        from .place_in_open_container import place_in_open_container as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "place_in_open_container", dict(destination=destination, destination_hints=destination_hints),
                execute, request_model=PlaceRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def open_drawer_by_handle(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        panel_hint: BoxHint,
        pull_distance_m: Annotated[float, Field(gt=0, le=0.35)] = 0.11,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Open a sliding drawer with a projecting knob on a vertical front face.

        Box the knob tightly in target_hints and a flat visible patch of the
        front face in panel_hint. Use an outward pull distance within available
        travel. This grasps, pulls, releases and backs away in one action.
        """
        from ..contracts import DrawerHandlePullRequest
        from ..settings import TargetActionSettings
        from .open_drawer_by_handle import open_drawer_by_handle as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "open_drawer_by_handle",
                dict(target_prompt=target_prompt, target_hints=target_hints, panel_hint=panel_hint,
                     pull_distance_m=pull_distance_m),
                execute, request_model=DrawerHandlePullRequest, settings_model=TargetActionSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def place_in_open_drawer(
        destination_hints: tuple[BoxHint, ...] | None = None,
        preferred_center_hint: BoxHint | None = None,
        destination: str | None = None,
        process_boundary: bool = False,
        floor_hints: tuple[BoxHint, ...] | None = None,
        front_hints: tuple[BoxHint, ...] | None = None,
        interior_hints: tuple[BoxHint, ...] | None = None,
    ) -> list[TextContent | ImageContent]:
        """Place a held object in an open drawer with a flat recessed floor.

        Supply destination_hints around visible floor and optionally mark a desired
        site with preferred_center_hint. Alternatively supply all three of floor_hints,
        front_hints and interior_hints around the floor patch, moving front face and
        entire exposed interior respectively. Either form accepts a preferred_center_hint
        on the observed floor and an optional destination label. Inspect returned RGB for containment.
        """
        from ..contracts import DrawerPlacementInput
        from .place_in_open_drawer import dispatch_drawer_placement

        fields = dict(destination_hints=destination_hints, preferred_center_hint=preferred_center_hint,
                      destination=destination, floor_hints=floor_hints, front_hints=front_hints,
                      interior_hints=interior_hints)
        request = {name: value for name, value in fields.items() if value is not None}
        if process_boundary:
            request["process_boundary"] = True
        with lock, redirect_stdout(sys.stderr):
            return active().run("place_in_open_drawer", request, dispatch_drawer_placement,
                                request_model=DrawerPlacementInput, settings_model=HorizontalSurfacePlaceSettings,
                                process_boundary=process_boundary)

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def slide_align_on_surface(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        reference_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Slide a flat elongated object on a horizontal support to align its long axis
        with an upright reference surface. Box the whole object, the interior of the
        reference face, and an exposed tabletop patch centered at the desired object
        center. Choose a clear path for the full rotating footprint. The empty hand
        pushes against a low side edge, turns and translates the object, then withdraws. Inspect final RGB
        for slip and residual yaw.
        """
        from ..contracts import SlideAlignRequest
        from ..settings import SurfaceSlideSettings
        from .slide_align import slide_align_on_surface
        arguments = dict(target_prompt=target_prompt, target_hints=target_hints,
                         reference_hints=reference_hints, destination_hints=destination_hints)
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "slide_align_on_surface", arguments, slide_align_on_surface,
                request_model=SlideAlignRequest, settings_model=SurfaceSlideSettings,
                process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def hang_headband_on_crossbar(
        destination_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        held_hints: tuple[BoxHint, ...] = (),
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Hang a held open-arch headset over a raised horizontal crossbar.
        Box the whole exposed horizontal bar, including both tips, tightly in the
        current view. When visible, box the complete held headset separately
        to refine its pose. Places the opening around a free part of the bar,
        lowers the inner headband crown, opens and withdraws. Inspect the
        after-return view to verify that the stand supports the headset.
        """
        from ..contracts import HangHeadbandRequest
        from ..settings import HangHeadbandSettings
        from .hang_headband import hang_headband_on_crossbar

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "hang_headband_on_crossbar",
                dict(destination_hints=destination_hints, held_hints=held_hints),
                hang_headband_on_crossbar, request_model=HangHeadbandRequest,
                settings_model=HangHeadbandSettings, process_boundary=process_boundary,
            )

    @server.tool(
        structured_output=False,
        annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
    )
    def close_drawer_by_handle(
        target_prompt: str,
        target_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        panel_hint: BoxHint,
        cabinet_hint: BoxHint,
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Push a sliding drawer closed using its protruding knob, release and withdraw.

        Box the knob, a flat patch on the drawer front and the front edge of the
        fixed cabinet roof. The last box should include a patch of the roof.
        """
        from ..contracts import DrawerCloseRequest
        from ..settings import TargetActionSettings
        from .close_drawer_by_handle import close_drawer_by_handle as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "close_drawer_by_handle",
                dict(target_prompt=target_prompt, target_hints=target_hints, panel_hint=panel_hint,
                     cabinet_hint=cabinet_hint),
                execute, request_model=DrawerCloseRequest, settings_model=TargetActionSettings,
                process_boundary=process_boundary,
            )

    @server.tool(structured_output=False, annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def pull_drawer_by_knob(
        knob_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        face_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Pull a horizontal sliding drawer outward by pinching its projecting round knob.
        Box the whole knob tightly and an exposed patch of the upright front panel.
        Uses an empty gripper, releases the knob and withdraws. Inspect the resulting opening.
        """
        from ..contracts import DrawerKnobRequest
        from ..settings import ActionSettings
        from .pull_drawer import pull_drawer_by_knob as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "pull_drawer_by_knob", dict(knob_hints=knob_hints, face_hints=face_hints),
                execute, request_model=DrawerKnobRequest, settings_model=ActionSettings,
                process_boundary=process_boundary,
            )

    @server.tool(structured_output=False, annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def release_above_drawer_rim(
        floor_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        front_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Release a compact held object through an open drawer, above its front rim.
        Use for low drops onto the floor of an open rectangular drawer. Box a visible
        patch of interior floor toward the desired free side, and the ENTIRE moving
        vertical front panel in a second box. Include both ends of the front panel.
        The robot infers an interior landing site behind the panel and withdraws.
        Inspect after-return RGB to check the object and earlier contents.
        """
        from ..contracts import DrawerRimReleaseRequest
        from ..settings import HorizontalSurfacePlaceSettings
        from .place_in_drawer import place_in_open_drawer as execute
        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "release_above_drawer_rim", dict(floor_hints=floor_hints, front_hints=front_hints),
                execute, request_model=DrawerRimReleaseRequest, settings_model=HorizontalSurfacePlaceSettings,
                process_boundary=process_boundary,
            )

    @server.tool(structured_output=False,
                 annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def open_knob_drawer(
        knob_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        front_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Open a closed shallow sliding drawer with a protruding knob.

        Box the knob tightly and a clear planar patch of the upright moving front.
        Pinch, pull straight outward, release and withdraw. Inspect returned RGB for opening.
        """
        from ..contracts import DrawerPullRequest
        from ..settings import ActionSettings
        from .knob_drawer import open_knob_drawer as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run(
                "open_knob_drawer", dict(knob_hints=knob_hints, front_hints=front_hints),
                execute, request_model=DrawerPullRequest, settings_model=ActionSettings,
                process_boundary=process_boundary,
            )

    @server.tool(structured_output=False,
                 annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False})
    def close_knob_drawer(
        knob_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        front_hints: Annotated[tuple[BoxHint, ...], Field(min_length=1)],
        process_boundary: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Press an open shallow drawer shut and withdraw the empty hand.

        Box its protruding knob tightly and a planar patch of the upright moving
        front face. The cabinet roof and open space must be visible. Check returned
        RGB for a seated drawer.
        """
        from ..contracts import DrawerPullRequest
        from ..settings import ActionSettings
        from .drawer_closure import close_knob_drawer as execute

        with lock, redirect_stdout(sys.stderr):
            return active().run("close_knob_drawer", dict(knob_hints=knob_hints, front_hints=front_hints),
                                execute, request_model=DrawerPullRequest, settings_model=ActionSettings,
                                process_boundary=process_boundary)
