"""Synchronous scene operations on one owned native SAPIEN scene."""
from dataclasses import dataclass
import importlib.metadata
import importlib.util
import threading
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .config import ArticulationConfig, CameraConfig, ObjectConfig, SceneConfig, SceneDefinition, local_file, rigid

CV_FROM_SAPIEN = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.],
                          [1., 0., 0., 0.], [0., 0., 0., 1.]])
_CONSTRUCTION_LOCK = threading.Lock()


def create_native_scene(*, gravity=None):
    """Create a RoboEden SAPIEN scene with PhysX PCM disabled."""
    import sapien

    # SAPIEN's factory reads process defaults. Keep the override scoped to
    # scene construction and restore the caller's defaults even on failure.
    with _CONSTRUCTION_LOCK:
        previous = sapien.physx.get_scene_config()
        config = sapien.physx.get_scene_config()
        config.enable_pcm = False
        if gravity is not None:
            config.gravity = gravity
        try:
            # The keyword overload resets unspecified settings to SDK defaults.
            sapien.physx.set_scene_config(config)
            return sapien.Scene()
        finally:
            sapien.physx.set_scene_config(previous)


def capabilities() -> dict:
    """Read dependency metadata without initializing rendering or physics."""
    names = ('sapien', 'numpy', 'scipy', 'pydantic')
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'available': all(v is not None for v in versions.values()) and
            all(importlib.util.find_spec(n) is not None for n in names),
            'versions': versions, 'renderer_verified': False}


def srdf_disabled_pairs(text):
    """Interpret every explicit pair irrespective of its descriptive reason."""
    pairs, seen = [], set()
    for entry in ET.fromstring(text).findall('disable_collisions'):
        pair = frozenset((entry.get('link1'), entry.get('link2')))
        if len(pair) != 2 or None in pair or '' in pair:
            raise ValueError('Invalid SRDF disabled collision pair')
        if pair not in seen:
            pairs.append(set(pair))
            seen.add(pair)
    return pairs


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    T_world_camera: np.ndarray
    segmentation: np.ndarray | None = None


class PhysicsScene:
    """Own a native scene. Mutations and stepping must be sequential."""

    def __init__(self, config: SceneConfig | None = None):
        import sapien
        if config is not None and not isinstance(config, SceneConfig):
            raise TypeError('config must be SceneConfig or None')
        self.config = SceneConfig.model_validate((config or SceneConfig()).model_dump())
        self._sapien = sapien
        self._actors, self._robots, self._cameras = {}, {}, {}
        self._object_configs, self._articulation_configs, self._camera_configs = {}, {}, {}
        self._ticks = 0
        self._closed = False
        self._native = create_native_scene(gravity=self.config.gravity)
        self._native.set_timestep(1 / self.config.physics_hz)
        self._native.set_ambient_light([.4] * 3)
        self._native.add_directional_light(list(self.config.directional_light_direction), [2 * self.config.directional_light_scale * c for c in self.config.directional_light_tint], shadow=True)
        if self.config.ground:
            self._native.add_ground(0)

    @property
    def native(self):
        """Advanced native scene access; callers must not independently step/close it."""
        if self._closed:
            raise RuntimeError('Scene is closed')
        return self._native

    def _pose(self, matrix):
        m = rigid(matrix)
        return self._sapien.Pose(m[:3, 3], Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]])

    def _name(self, name):
        self.native
        if name == 'ground' or name in self._actors or name in self._robots or name in self._cameras:
            raise ValueError('Name already used or reserved: ' + name)

    def add_object(self, config: ObjectConfig):
        if not isinstance(config, ObjectConfig):
            raise TypeError('config must be ObjectConfig')
        config = ObjectConfig.model_validate(config.model_dump())
        self._name(config.name)
        if len(self._actors) + len(self._robots) >= 128:
            raise ValueError('Scene entity limit reached')
        b = self.native.create_actor_builder()
        material = self._sapien.physx.PhysxMaterial(config.friction, config.friction, config.restitution)
        if config.shape == 'box':
            b.add_box_collision(half_size=config.half_size, material=material, density=config.density)
            b.add_box_visual(half_size=config.half_size, material=config.color)
        elif config.shape == 'sphere':
            b.add_sphere_collision(radius=config.radius, material=material, density=config.density)
            b.add_sphere_visual(radius=config.radius, material=config.color)
        else:
            b.add_visual_from_file(config.visual_mesh, scale=config.scale, pose=self._pose(config.T_object_visual))
            for i, path in enumerate(config.collision_meshes):
                density = config.collision_density_overrides.get(i, config.density)
                b.add_convex_collision_from_file(path, scale=config.scale, material=material, density=density)
        b.initial_pose = self._pose(config.T_world_object)
        actor = b.build(name=config.name) if config.body_type == 'dynamic' else b.build_static(name=config.name)
        self._actors[config.name] = actor
        self._object_configs[config.name] = config
        return actor

    def load_articulation(self, config: ArticulationConfig):
        if not isinstance(config, ArticulationConfig):
            raise TypeError('config must be ArticulationConfig')
        config = ArticulationConfig.model_validate(config.model_dump())
        self._name(config.name)
        if len(self._actors) + len(self._robots) >= 128:
            raise ValueError('Scene entity limit reached')
        path = local_file(config.urdf_path)
        xml = ET.parse(path)
        for mesh in xml.iter('mesh'):
            local_file(str((path.parent / mesh.attrib['filename']).resolve()))
        from roboeden_robot.joint_coupling import JointCoupling
        coupling=JointCoupling(xml.getroot())
        joint_xml={j.get('name'):j for j in xml.getroot().findall('joint')}
        for j in joint_xml.values():
            m=j.find('mimic')
            if m is not None:
                source=joint_xml[m.get('joint')]
                if (j.find('parent').get('link')!=source.find('parent').get('link')
                        or float(m.get('multiplier','1'))!=1. or float(m.get('offset','0'))!=0.):
                    raise ValueError('Validated SAPIEN mimic adapter requires sibling joints with multiplier 1 and offset 0')
        efforts = {}
        for joint in xml.getroot().findall('joint'):
            if joint.attrib['type'] == 'fixed':
                continue
            if joint.attrib['type'] not in ('revolute', 'prismatic'):
                raise ValueError('Only finite independent revolute/prismatic joints are supported')
            limit = joint.find('limit')
            effort = float(limit.attrib['effort']) if limit is not None else 0
            if not np.isfinite(effort) or effort <= 0:
                raise ValueError('Movable joints require positive URDF effort')
            efforts[joint.attrib['name']] = effort
        loader = self.native.create_urdf_loader()
        loader.fix_root_link = config.fixed_root
        loader.parse_srdf = srdf_disabled_pairs
        if config.collision_meshes:
            parse = loader.parse
            def parse_with_collisions(*args, **kwargs):
                result = parse(*args, **kwargs)
                builders = {link.name: link for art in result[0] for link in art.link_builders}
                if not set(config.collision_meshes) <= builders.keys():
                    raise ValueError('Collision replacement references unknown URDF links')
                for name, paths in config.collision_meshes.items():
                    link = builders[name]
                    material = link.collision_records[0].material if link.collision_records else None
                    link.collision_records.clear()
                    for path in paths:
                        link.add_convex_collision_from_file(path, material=material)
                return result
            loader.parse = parse_with_collisions
        robot = loader.load(str(path))
        if robot is None:
            raise RuntimeError('URDF loader failed')
        try:
            joints = robot.get_active_joints()
            names = [j.name for j in joints]
            if set(config.initial_joints) != set(names):
                raise ValueError('initial_joints must specify every active joint exactly: ' + str(names))
            limits = np.asarray(robot.get_qlimits(), dtype=float)
            coupling.expand(config.initial_joints)
            q = np.array([config.initial_joints[n] for n in names], dtype=np.float32)
            if not np.isfinite(limits).all() or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                raise ValueError('Joint limits must be finite and contain the initial state')
            robot.set_root_pose(self._pose(config.T_world_root))
            robot.set_qpos(q)
            for joint, value in zip(joints, q):
                damping = config.joint_damping.get(joint.name, config.damping)
                joint.set_drive_property(stiffness=config.stiffness, damping=damping, force_limit=efforts[joint.name])
                joint.set_drive_target(float(value))
            self._robots[config.name] = dict(robot=robot, names=names, joints=joints, limits=limits,
                                            compensate=config.gravity_compensation,coupling=coupling)
            self._articulation_configs[config.name] = config
        except Exception:
            self.native.remove_articulation(robot)
            raise
        return robot

    def set_joint_targets(self, articulation: str, targets: dict[str, float]) -> None:
        self.native
        entry = self._robots[articulation]
        if not targets or not set(targets).issubset(entry['names']):
            raise ValueError('Unknown or empty joint targets')
        if any(n not in entry['coupling'].independent_names for n in targets):
            current=dict(zip(entry['names'],entry['robot'].get_qpos()));current.update(targets)
            entry['coupling'].expand(current)
        expanded={}
        for n,(source,a,b) in entry['coupling'].mapping.items():
            if source in targets:expanded[n]=targets[source]*a+b
        targets={**targets,**expanded}
        for name, value in targets.items():
            index = entry['names'].index(name)
            if not np.isfinite(value) or not entry['limits'][index, 0] <= np.float32(value) <= entry['limits'][index, 1]:
                raise ValueError('Joint target exceeds limits: ' + name)
        for name, value in targets.items():
            entry['joints'][entry['names'].index(name)].set_drive_target(float(value))

    def add_camera(self, config: CameraConfig):
        if not isinstance(config, CameraConfig):
            raise TypeError('config must be CameraConfig')
        config = CameraConfig.model_validate(config.model_dump())
        self._name(config.name)
        if len(self._cameras) >= 8:
            raise ValueError('At most eight cameras')
        pose = self._pose(np.asarray(config.T_parent_camera) @ CV_FROM_SAPIEN)
        args = (config.width, config.height, config.fovy, config.near, config.far)
        if config.parent is None:
            camera = self.native.add_camera(config.name, *args)
            camera.entity.set_pose(pose)
        else:
            robot, link = config.parent
            links = {l.name: l.entity for l in self._robots[robot]['robot'].get_links()}
            camera = self.native.add_mounted_camera(config.name, links[link], pose, *args)
        if config.K is not None:
            k = np.asarray(config.K)
            camera.set_perspective_parameters(config.near, config.far, k[0, 0], k[1, 1], k[0, 2], k[1, 2], k[0, 1])
        self._cameras[config.name] = camera
        self._camera_configs[config.name] = config
        return camera

    def step_simulation(self, steps: int = 1, *, joint_forces=None) -> None:
        scene = self.native
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 10000:
            raise ValueError('steps must be an integer in [1,10000]')
        # Explicit efforts must be added after passive-force compensation, not
        # overwritten by it. Validate every vector before changing native state.
        forces = {}
        for name, values in ({} if joint_forces is None else joint_forces).items():
            if name not in self._robots:
                raise ValueError('Unknown articulation for joint forces: ' + name)
            values = np.array(values, dtype=float, copy=True)
            if values.shape != self._robots[name]['robot'].get_qpos().shape or not np.isfinite(values).all():
                raise ValueError('Joint forces must be finite and match articulation DOFs: ' + name)
            forces[name] = values
        for _ in range(steps):
            for name, entry in self._robots.items():
                if entry['compensate'] or name in forces:
                    robot = entry['robot']
                    applied = (robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
                               if entry['compensate'] else np.zeros_like(forces[name]))
                    robot.set_qf(applied + forces[name] if name in forces else applied)
            scene.step()
            self._ticks += 1

    def get_scene_definition(self) -> SceneDefinition:
        """Return independent initial declarations, excluding runtime mutations."""
        self.native
        return SceneDefinition.model_validate(dict(config=self.config.model_dump(),
            objects=[c.model_dump() for c in self._object_configs.values()],
            articulations=[c.model_dump() for c in self._articulation_configs.values()],
            cameras=[c.model_dump() for c in self._camera_configs.values()]))

    def get_link_pose(self, articulation: str, link: str) -> np.ndarray:
        """Return a diagnostic copy of the world pose of an articulation link."""
        self.native
        links = {entry.name: entry for entry in self._robots[articulation]['robot'].get_links()}
        return links[link].entity.pose.to_transformation_matrix().astype(np.float64)

    def get_object_config(self, name: str) -> ObjectConfig:
        self.native
        return ObjectConfig.model_validate(self._object_configs[name].model_dump())

    def get_object_pose(self, name: str) -> np.ndarray:
        self.native
        return self._actors[name].pose.to_transformation_matrix().astype(np.float64)

    def set_object_pose(self, name: str, T_world_object) -> None:
        """Set a diagnostic object pose without advancing physics or its declaration."""
        self.native
        self._actors[name].set_pose(self._pose(T_world_object))

    def get_scene_state(self) -> dict:
        self.native
        return dict(step_index=self._ticks, sim_time=self._ticks/self.config.physics_hz,
            objects={n: dict(T_world_object=a.pose.to_transformation_matrix().tolist()) for n, a in self._actors.items()},
            articulations={n: dict(T_world_root=v['robot'].get_root_pose().to_transformation_matrix().tolist(),
                joints=dict(zip(v['names'], v['robot'].get_qpos().tolist())),
                joint_velocities=dict(zip(v['names'], v['robot'].get_qvel().tolist())),
                targets={j.name: float(j.get_drive_target()[0]) for j in v['joints']},
                joint_limits=v['limits'].tolist()) for n, v in self._robots.items()},
            cameras=list(self._cameras), contact_count=len(self.native.get_contacts()))

    def capture_observation(self, cameras=None, *, include_segmentation: bool = False) -> dict[str, CameraFrame]:
        """Diagnostic calibrated RGB-D; segmentation contains native entity IDs."""
        scene = self.native
        selection = list(self._cameras) if cameras is None else list(cameras)
        if not selection or len(set(selection)) != len(selection) or any(n not in self._cameras for n in selection):
            raise ValueError('Select existing, unique cameras')
        scene.update_render()
        result = {}
        for name in selection:
            camera = self._cameras[name]
            camera.take_picture()
            color, position = camera.get_picture('Color'), camera.get_picture('Position')
            valid = (position[..., 3] < 1) & np.isfinite(position[..., 2]) & (-position[..., 2] > 0)
            result[name] = CameraFrame(
                np.clip(color[..., :3]*255, 0, 255).astype(np.uint8),
                np.where(valid, -position[..., 2], 0).astype(np.float32),
                camera.get_intrinsic_matrix().copy(),
                (camera.get_global_pose().to_transformation_matrix() @ CV_FROM_SAPIEN.T).copy(),
                camera.get_picture('Segmentation')[..., 1].copy() if include_segmentation else None)
        return result

    def close(self) -> None:
        if not self._closed:
            self._cameras.clear()
            self._robots.clear()
            self._actors.clear()
            self._object_configs.clear()
            self._articulation_configs.clear()
            self._camera_configs.clear()
            self._native = None
            self._closed = True

    def __enter__(self):
        self.native
        return self

    def __exit__(self, *args):
        self.close()


Scene = PhysicsScene
