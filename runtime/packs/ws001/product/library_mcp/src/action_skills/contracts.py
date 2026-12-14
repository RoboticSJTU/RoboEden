"""Task-facing inputs; camera hints refer to the current cached observation."""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BoxHint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    camera_id: str = Field(min_length=1)
    bbox_xyxy: tuple[float, float, float, float] = Field(
        description="[x_min, y_min, x_max, y_max], normalized to [0, 1] by image width and height."
    )

    @model_validator(mode="after")
    def valid_box(self):
        x0, y0, x1, y1 = self.bbox_xyxy
        if not 0 <= x0 < x1 <= 1 or not 0 <= y0 < y1 <= 1:
            raise ValueError("Expected a normalized nonempty xyxy box")
        return self


def validate_hints(hints):
    if len({h.camera_id for h in hints}) != len(hints):
        raise ValueError("Use at most one hint per camera")


class TargetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    target_prompt: str = Field(min_length=1, max_length=200)
    target_hints: tuple[BoxHint, ...] = Field(min_length=1)
    contact_hints: tuple[BoxHint, ...] = ()

    @model_validator(mode="after")
    def valid_target(self):
        if not self.target_prompt.strip():
            raise ValueError("Target description is empty")
        validate_hints(self.target_hints)
        validate_hints(self.contact_hints)
        return self


class VerticalGraspRequest(TargetRequest):
    support_hint: BoxHint | None = None
    grasp_raise_m: float = Field(default=0.0, ge=0.0, le=0.016)


class TargetViewRequest(TargetRequest):
    steep_view: bool = False
    low_front_view: bool = False

    @model_validator(mode="after")
    def one_view_direction(self):
        if self.steep_view and self.low_front_view:
            raise ValueError("Select one explicit view direction")
        return self


class PlaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    destination: str | None = None
    destination_hints: tuple[BoxHint, ...] = Field(min_length=1)
    center_on_support: bool = False

    @model_validator(mode="after")
    def valid_destination(self):
        validate_hints(self.destination_hints)
        if self.destination is not None and not self.destination.strip():
            raise ValueError("Destination description is empty")
        return self


class DrawerHandlePullRequest(TargetRequest):
    panel_hint: BoxHint
    pull_distance_m: float = Field(default=0.11, gt=0, le=0.35)


class DrawerPlacementInput(BaseModel):
    """Original MCP inputs, retained until the selected placement mode is validated."""
    model_config = ConfigDict(extra="forbid")
    destination_hints: tuple[BoxHint, ...] | None = None
    floor_hints: tuple[BoxHint, ...] | None = None
    front_hints: tuple[BoxHint, ...] | None = None
    interior_hints: tuple[BoxHint, ...] | None = None
    preferred_center_hint: BoxHint | None = None
    destination: str | None = None
    process_boundary: bool = False


class DrawerPlaceRequest(PlaceRequest):
    preferred_center_hint: BoxHint | None = None

class SlideAlignRequest(TargetRequest):
    reference_hints: tuple[BoxHint, ...] = Field(min_length=1)
    destination_hints: tuple[BoxHint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_alignment(self):
        validate_hints(self.reference_hints)
        validate_hints(self.destination_hints)
        return self

class HangHeadbandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    destination_hints: tuple[BoxHint, ...] = Field(min_length=1)
    held_hints: tuple[BoxHint, ...] = ()

    @model_validator(mode="after")
    def valid_boxes(self):
        validate_hints(self.destination_hints)
        validate_hints(self.held_hints)
        return self


class DrawerCloseRequest(TargetRequest):
    panel_hint: BoxHint
    cabinet_hint: BoxHint


class DrawerPullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    knob_hints: tuple[BoxHint, ...] = Field(min_length=1)
    front_hints: tuple[BoxHint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_drawer_boxes(self):
        validate_hints(self.knob_hints)
        validate_hints(self.front_hints)
        return self


class DrawerPlacementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    floor_hints: tuple[BoxHint, ...] = Field(min_length=1)
    front_hints: tuple[BoxHint, ...] = Field(min_length=1)
    interior_hints: tuple[BoxHint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_drawer_boxes(self):
        for hints in (self.floor_hints, self.front_hints, self.interior_hints):
            validate_hints(hints)
        return self


class DrawerKnobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    knob_hints: tuple[BoxHint, ...] = Field(min_length=1)
    face_hints: tuple[BoxHint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_views(self):
        validate_hints(self.knob_hints)
        validate_hints(self.face_hints)
        return self


class DrawerRimReleaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    floor_hints: tuple[BoxHint, ...] = Field(min_length=1)
    front_hints: tuple[BoxHint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_views(self):
        validate_hints(self.floor_hints)
        validate_hints(self.front_hints)
        return self
