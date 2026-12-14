"""Strict repair and pose contracts, in the asset's metric local frame."""
from typing import Literal
import math
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

class Edit(Contract):
    kind: Literal['cut_elliptic_cylinder','elliptic_scale']
    center: list[float] = Field(min_length=3,max_length=3)
    axis: list[float] = Field(min_length=3,max_length=3)
    radial_u: list[float] = Field(min_length=3,max_length=3)
    radius_u: float = Field(gt=0,le=10)
    radius_v: float = Field(gt=0,le=10)
    axial_min: float
    axial_max: float
    target_radius: float = Field(gt=0,le=10)
    selection_radius: float = Field(gt=0,le=10)
    feather: float = Field(ge=0,le=1)
    reason: str = Field(min_length=1)

    @model_validator(mode='after')
    def directions(self):
        if self.axial_max<=self.axial_min: raise ValueError('axial_max must exceed axial_min')
        if math.sqrt(sum(v*v for v in self.axis))<1e-8: raise ValueError('axis cannot be zero')
        return self

class RepairPlan(Contract):
    action: Literal['repair','keep','needs_more_evidence']
    rationale: str = Field(min_length=1)
    confidence: float = Field(ge=0,le=1)
    operations: list[Edit] = Field(max_length=8)

    @model_validator(mode='after')
    def consistent(self):
        if (self.action=='repair') != bool(self.operations): raise ValueError('repair requires operations; keep/needs_more_evidence require an empty list')
        return self
