"""Strict, bounded scene-building inputs; all lengths are metres, angles radians."""
from pathlib import Path
from typing import Annotated, Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Number = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Damping = Annotated[float, Field(ge=0, le=10000, allow_inf_nan=False)]
Density = Annotated[float, Field(gt=0, le=100000, allow_inf_nan=False)]
Name = Annotated[str, Field(pattern=r'^[A-Za-z][A-Za-z0-9_-]{0,63}$')]
Vec3 = tuple[Number, Number, Number]
Matrix = list[list[Number]]

def identity():
    return np.eye(4).tolist()

def rigid(value):
    m = np.asarray(value, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0,0,0,1], atol=1e-7) or not np.allclose(m[:3,:3].T @ m[:3,:3], np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(m[:3,:3]), 1, atol=1e-6):
        raise ValueError('Expected a finite rigid 4x4 transform')
    return m

def local_file(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError('Expected an existing absolute file path: ' + str(path))
    return path.resolve()

class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

LightChannel = Annotated[float, Field(ge=0, le=1)]

class SceneConfig(Input):
    physics_hz: Annotated[int, Field(ge=1)] = 240
    gravity: Vec3 = (0, 0, -9.81)
    ground: bool = True
    # Linear intensity multiplier for the default directional light; ambient fill is unchanged.
    directional_light_scale: LightChannel = 1.0
    # RGB channel gains in linear light, independent of the neutral ambient fill.
    directional_light_tint: tuple[LightChannel, LightChannel, LightChannel] = (1, 1, 1)

    # World-space direction travelled by light rays.
    directional_light_direction: Vec3 = (.3, .5, -1)

    @model_validator(mode='after')
    def validate_light_direction(self):
        if not any(self.directional_light_direction):
            raise ValueError('Directional light requires a nonzero direction')
        return self

class ObjectConfig(Input):
    name: Name
    shape: Literal['box', 'sphere', 'mesh'] = 'box'
    body_type: Literal['dynamic', 'static'] = 'dynamic'
    T_world_object: Matrix = Field(default_factory=identity)
    half_size: tuple[Positive, Positive, Positive] = (.025, .025, .025)
    radius: Positive = .025
    visual_mesh: str | None = None
    T_object_visual: Matrix = Field(default_factory=identity)
    collision_meshes: list[str] = Field(default_factory=list, max_length=300)
    scale: tuple[Positive, Positive, Positive] = (1, 1, 1)
    density: Density = 500
    # Optional densities in kg/m³, keyed by index into collision_meshes.
    collision_density_overrides: dict[int, Density] = Field(default_factory=dict, max_length=300)
    friction: Annotated[float, Field(ge=0, le=10, allow_inf_nan=False)] = .7
    restitution: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0
    color: tuple[Number, Number, Number] = (.2, .5, .8)

    @model_validator(mode='after')
    def validate_geometry(self):
        rigid(self.T_world_object)
        rigid(self.T_object_visual)
        if any(x < 0 or x > 1 for x in self.color): raise ValueError('RGB color must be in [0,1]')
        if self.shape == 'mesh':
            if not self.visual_mesh:
                raise ValueError('Mesh requires visual_mesh')
            if self.body_type == 'dynamic' and not self.collision_meshes:
                raise ValueError('Dynamic mesh requires explicit convex collision_meshes')
            local_file(self.visual_mesh)
            for path in self.collision_meshes: local_file(path)
        elif self.visual_mesh or self.collision_meshes:
            raise ValueError('Mesh fields require shape=mesh')
        if self.collision_density_overrides:
            if self.shape != 'mesh' or self.body_type != 'dynamic':
                raise ValueError('Collision density overrides require a dynamic mesh')
            if any(not 0 <= i < len(self.collision_meshes) for i in self.collision_density_overrides):
                raise ValueError('Collision density override index is outside collision_meshes')
        return self

class ArticulationConfig(Input):
    name: Name
    urdf_path: str
    collision_meshes: dict[Name, list[str]] = Field(default_factory=dict)
    T_world_root: Matrix = Field(default_factory=identity)
    fixed_root: bool = True
    initial_joints: dict[str, Number] = Field(default_factory=dict)
    stiffness: Annotated[float, Field(ge=0, le=100000, allow_inf_nan=False)] = 400
    damping: Damping = 40
    joint_damping: dict[Name, Damping] = Field(default_factory=dict)
    gravity_compensation: bool = True

    @model_validator(mode='after')
    def validate_robot(self):
        rigid(self.T_world_root)
        if not self.joint_damping.keys() <= self.initial_joints.keys():
            raise ValueError('joint_damping must refer to a configured movable joint')
        if local_file(self.urdf_path).suffix.lower() != '.urdf': raise ValueError('Expected URDF')
        for paths in self.collision_meshes.values():
            if not paths: raise ValueError('Collision replacement requires at least one convex mesh')
            for path in paths: local_file(path)
        return self

class CameraConfig(Input):
    name: Name
    T_parent_camera: Matrix = Field(default_factory=identity)  # OpenCV right/down/forward
    parent: tuple[Name, Name] | None = None  # registered articulation name, link name
    K: Matrix | None = None
    width: Annotated[int, Field(ge=1)] = 256
    height: Annotated[int, Field(ge=1)] = 256
    fovy: Annotated[float, Field(gt=.05, lt=3, allow_inf_nan=False)] = 1.0
    near: Positive = .01
    far: Positive = 10

    @model_validator(mode='after')
    def validate_camera(self):
        rigid(self.T_parent_camera)
        if self.K is not None:
            k = np.asarray(self.K, dtype=float)
            if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]) or k[1, 0] != 0:
                raise ValueError("K must be a finite pinhole 3x3 matrix")
        if self.near >= self.far: raise ValueError('Require near < far')
        return self


class SceneDefinition(Input):
    """Serializable initial configuration for the native SAPIEN scene.

    Configurations are copied during application; runtime poses and native handles
    are never part of this declaration. Paths retain the same absolute-file
    contract as the component configurations.
    """
    config: SceneConfig = Field(default_factory=SceneConfig)
    objects: list[ObjectConfig] = Field(default_factory=list, max_length=128)
    articulations: list[ArticulationConfig] = Field(default_factory=list, max_length=128)
    cameras: list[CameraConfig] = Field(default_factory=list, max_length=8)

    @model_validator(mode='after')
    def validate_names(self):
        names = [entry.name for entries in (self.objects, self.articulations, self.cameras) for entry in entries]
        if len(names) != len(set(names)) or 'ground' in names:
            raise ValueError('Scene names must be unique and cannot be ground')
        if len(self.objects) + len(self.articulations) > 128:
            raise ValueError('Scene entity limit reached')
        return self

    def apply_to(self, scene) -> None:
        """Add declarations to an existing scene without stepping it.

        The existing scene owns its global configuration. Articulations precede
        cameras, allowing parent links to be resolved. Application is sequential;
        if an entry fails, preceding additions remain in the scene.
        """
        snapshot = type(self).model_validate(self.model_dump())
        for entry in snapshot.articulations:
            scene.load_articulation(entry)
        for entry in snapshot.objects:
            scene.add_object(entry)
        for entry in snapshot.cameras:
            scene.add_camera(entry)

    def build(self, scene_type):
        """Create ``scene_type(config)`` and apply all entries; close on failure."""
        snapshot = type(self).model_validate(self.model_dump())
        scene = scene_type(snapshot.config)
        try:
            snapshot.apply_to(scene)
        except Exception as error:
            try:
                scene.close()
            except Exception as cleanup_error:
                error.add_note(f'Scene cleanup also failed: {cleanup_error}')
            raise
        return scene
