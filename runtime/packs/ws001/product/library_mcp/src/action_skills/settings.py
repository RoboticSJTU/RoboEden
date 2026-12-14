"""Developer-owned action settings, read once at the start of each action."""

from pathlib import Path
import tomllib
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_PATH = Path(__file__).with_name("config.toml")
Count = Annotated[int, Field(strict=True, gt=0)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @classmethod
    def package_defaults(cls, package_config):
        return {}


class ActionSettings(Settings):
    camera_ids: Literal["all"] | tuple[str, ...] = "all"

    @model_validator(mode="after")
    def valid_cameras(self):
        if self.camera_ids != "all" and (
            not self.camera_ids
            or any(not name.strip() for name in self.camera_ids)
            or len(set(self.camera_ids)) != len(self.camera_ids)
        ):
            raise ValueError("Use all cameras or a nonempty list of distinct camera names")
        return self

    @property
    def target_camera_ids(self):
        """None selects every configured robot camera in the perception helpers."""
        return None if self.camera_ids == "all" else self.camera_ids


class TargetActionSettings(ActionSettings):
    target_cloud_radius_m: Annotated[float, Field(strict=True, ge=0)] | None = None
    target_cloud_max_isolated_points: Annotated[int, Field(strict=True, ge=0)] | None = None


class VerticalLiftGraspSettings(TargetActionSettings):
    max_candidates: Count
    max_anchors: Count
    roll_samples: Count
    lift_m: float = Field(default=0.12, ge=0)

    @classmethod
    def package_defaults(cls, package_config):
        defaults = tomllib.loads(Path(package_config).read_text())["grasping"]
        return {key: defaults[key] for key in ("max_candidates", "max_anchors", "roll_samples")}


class PlaceSampling(Settings):
    max_sites: Count = 16
    yaw_samples: Count = 36


class HorizontalSurfacePlaceSettings(ActionSettings):
    pose_sampling: PlaceSampling = Field(default_factory=PlaceSampling)
    retreat_m: float = Field(default=0.12, ge=0)


class ViewAngles(Settings):
    """Target-centred azimuth/elevation and optical-axis roll, in degrees."""

    azimuth_deg: tuple[float, float] | None = None
    elevation_deg: tuple[float, float] | None = None
    roll_deg: tuple[float, float] | None = None

    @model_validator(mode="after")
    def valid_angles(self):
        for name in ("azimuth_deg", "roll_deg"):
            bounds = getattr(self, name)
            if bounds is not None and any(not -180 <= x <= 180 for x in bounds):
                raise ValueError(
                    f"{name} must be within [-180, 180]; lower > upper crosses the seam"
                )
        if self.elevation_deg is not None:
            low, high = self.elevation_deg
            if not -90 <= low <= high <= 90:
                raise ValueError("elevation_deg must be ordered within [-90, 90]")
        return self


class ViewSampling(Settings):
    azimuth_step_deg: float = Field(default=45, gt=0, le=360)
    elevation_deg: tuple[float, ...] = (-45, 0, 45, 90)
    roll_deg: tuple[float, ...] = (0,)
    distance_offsets_m: tuple[float, ...] = (0, 0.1, 0.2)
    constrained_axis_samples: Count = 3

    @model_validator(mode="after")
    def valid_samples(self):
        if any(not -90 <= v <= 90 for v in self.elevation_deg):
            raise ValueError("Sample elevation must be within [-90, 90]")
        if any(not -180 <= v <= 180 for v in self.roll_deg):
            raise ValueError("Sample roll must be within [-180, 180]")
        if any(v < 0 for v in self.distance_offsets_m):
            raise ValueError("Distance offsets must be nonnegative")
        return self


class LocalizedTargetViewSettings(TargetActionSettings):
    pose_sampling: ViewSampling = Field(default_factory=ViewSampling)
    distance_range_m: tuple[float, float] | None = None
    angle_constraints: ViewAngles = Field(default_factory=ViewAngles)

    @model_validator(mode="after")
    def valid_distance(self):
        if (
            self.distance_range_m is not None
            and self.distance_range_m[0] > self.distance_range_m[1]
        ):
            raise ValueError("Expected an ordered distance range in metres")
        return self


def load_settings(action, model, package_config, path=CONFIG_PATH):
    values = tomllib.loads(Path(path).read_text()).get(action, {})
    return model.model_validate({**model.package_defaults(package_config), **values})


class SurfaceSlideSettings(TargetActionSettings):
    approach_m: float = Field(default=0.07, gt=0)
    fingertip_beyond_tcp_m: float = Field(default=0.0095, ge=0)
    pad_half_thickness_m: float = Field(default=.00875, gt=0)
    pad_half_span_m: float = Field(default=.0152, gt=0)
    support_clearance_m: float = Field(default=.007, gt=0)
    side_preload_m: float = Field(default=.002, ge=0, le=.004)
    side_standoff_m: float = Field(default=.030, gt=0)


class HangHeadbandSettings(ActionSettings):
    retreat_m: float = Field(default=.11, gt=0)
    approach_m: float = Field(default=.065, gt=0)
    release_clearance_m: float = Field(default=.013, gt=0)
    shell_cell_m: float = Field(default=.006, gt=0)
