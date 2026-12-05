from pathlib import Path
import numpy as np
import pytest
from roboeden_sapien import (
    Scene, SceneConfig, ObjectConfig, ArticulationConfig, CameraConfig, capabilities, create_native_scene,
)
from roboeden_simulator_bridge import PhysicsBackend, PhysicsConfig, SimulatorBridge, JointPositionCommand

ROOT = Path(__file__).resolve().parents[3]


def test_pcm_is_disabled_for_new_scenes_without_leaking_process_defaults(monkeypatch):
    import sapien

    previous = sapien.physx.get_scene_config()
    ambient_gravity = (0, 0, -3)
    try:
        sapien.physx.set_scene_config(enable_pcm=True, gravity=ambient_gravity, enable_tgs=False)
        native = create_native_scene()
        assert not native.get_physx_system().config.enable_pcm
        assert not native.get_physx_system().config.enable_tgs
        np.testing.assert_allclose(native.get_physx_system().config.gravity, ambient_gravity)
        with Scene(SceneConfig(ground=False, gravity=(0, 0, -6))) as scene:
            assert not scene.native.get_physx_system().config.enable_pcm
            np.testing.assert_allclose(scene.native.get_physx_system().config.gravity, (0, 0, -6))
        assert sapien.physx.get_scene_config().enable_pcm
        assert not sapien.physx.get_scene_config().enable_tgs
        np.testing.assert_allclose(sapien.physx.get_scene_config().gravity, ambient_gravity)

        def fail_factory():
            assert not sapien.physx.get_scene_config().enable_pcm
            raise RuntimeError('native scene unavailable')

        monkeypatch.setattr(sapien, 'Scene', fail_factory)
        with pytest.raises(RuntimeError, match='native scene unavailable'):
            create_native_scene(gravity=(0, 0, -6))
        assert sapien.physx.get_scene_config().enable_pcm
        np.testing.assert_allclose(sapien.physx.get_scene_config().gravity, ambient_gravity)
    finally:
        sapien.physx.set_scene_config(previous)


@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_definition_build_closes_on_failure_and_preserves_original_error(cleanup_fails):
    from roboeden_sapien import SceneDefinition

    closed = []

    class FailedScene:
        def __init__(self, config):
            pass

        def add_object(self, config):
            raise ValueError('invalid asset declaration')

        def close(self):
            closed.append(True)
            if cleanup_fails:
                raise RuntimeError('native cleanup failure')

    definition = SceneDefinition(objects=[ObjectConfig(name='box')])
    with pytest.raises(ValueError, match='invalid asset declaration') as error:
        definition.build(FailedScene)
    assert closed == [True]
    if cleanup_fails:
        assert 'native cleanup failure' in '\n'.join(error.value.__notes__)

def transform(z=0, x=0):
    t = np.eye(4); t[:3, 3] = [x, 0, z]; return t.tolist()


def test_invalid_configs():
    bad = np.eye(4); bad[0, 0] = -1
    with pytest.raises(ValueError): ObjectConfig(name='cube', T_world_object=bad.tolist())
    with pytest.raises(ValueError): SceneConfig(gravity=(0, 0, float('nan')))
    with pytest.raises(ValueError): ObjectConfig(name='../escape')
    with pytest.raises(ValueError): ObjectConfig(name='mesh', shape='mesh')
    with pytest.raises(ValueError): CameraConfig(name='cam', near=2, far=1)
    with pytest.raises(ValueError): CameraConfig(name='cam', K=np.zeros((3,3)).tolist())


def test_static_visual_only_mesh_roundtrip_and_dynamic_collision_requirement(tmp_path):
    import sapien
    from roboeden_sapien import SceneDefinition

    mesh = tmp_path / 'tetrahedron.obj'
    mesh.write_text('v -0.1 -0.1 0\nv 0.1 -0.1 0\nv 0 0.1 0\nv 0 0 0.2\n'
                    'f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n')
    with pytest.raises(ValueError):
        ObjectConfig(name='dynamic_mesh', shape='mesh', visual_mesh=str(mesh))
    with pytest.raises(ValueError):
        ObjectConfig(name='static_mesh', shape='mesh', body_type='static')
    with pytest.raises(ValueError):
        ObjectConfig(name='missing_mesh', shape='mesh', body_type='static',
                     visual_mesh=str(tmp_path / 'missing.obj'))
    dynamic = ObjectConfig(name='dynamic_mesh', shape='mesh', visual_mesh=str(mesh),
                           collision_meshes=[str(mesh)])
    assert dynamic.collision_meshes == [str(mesh)]
    for overrides in ({-1: 7800}, {1: 7800}, {0: 0}, {0: float('inf')}):
        with pytest.raises(ValueError):
            ObjectConfig.model_validate(dict(dynamic.model_dump(), collision_density_overrides=overrides))
    for fields in (dict(dynamic.model_dump(), body_type='static'), {'name': 'box'}):
        with pytest.raises(ValueError, match='require a dynamic mesh'):
            ObjectConfig.model_validate(dict(fields, collision_density_overrides={0: 7800}))
    camera_pose = np.diag([1., -1., -1., 1.]); camera_pose[2, 3] = .6
    config = ObjectConfig(name='visual_only', shape='mesh', body_type='static', visual_mesh=str(mesh))
    with Scene(SceneConfig(ground=False)) as world:
        actor = world.add_object(config)
        body = actor.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
        assert body.get_collision_shapes() == []
        world.add_camera(CameraConfig(name='camera', width=96, height=96,
                                      T_parent_camera=camera_pose.tolist()))
        definition = SceneDefinition.model_validate_json(world.get_scene_definition().model_dump_json())
    assert definition.objects[0].collision_meshes == []
    with definition.build(Scene) as restored:
        image = restored.capture_observation(include_segmentation=True)['camera']
        assert np.count_nonzero(image.segmentation) > 100
        assert np.count_nonzero(image.depth > 0) > 100
        assert 'visual_only' in restored.get_scene_state()['objects']


def test_physics_rgbd_targets_and_lifecycle(tmp_path):
    assert capabilities()['available']
    world = Scene()
    with world:
        world.add_object(ObjectConfig(name='table', body_type='static', half_size=(.3, .3, .025), T_world_object=transform(.375)))
        world.add_object(ObjectConfig(name='cube', T_world_object=transform(.7)))
        with pytest.raises(ValueError): world.add_object(ObjectConfig(name='cube'))
        with pytest.raises(ValueError): world.step_simulation(0)
        assert world.get_scene_state()['step_index'] == 0
        world.step_simulation(240)
        assert .42 < world.get_scene_state()['objects']['cube']['T_world_object'][2][3] < .44
        t = np.diag([1., -1., -1., 1.]); t[2,3] = 1.4
        world.add_camera(CameraConfig(name='overhead', T_parent_camera=t.tolist(), width=96, height=80))
        image = world.capture_observation(include_segmentation=True)['overhead']
        assert image.depth.shape == image.segmentation.shape == (80,96)
        assert image.depth.dtype == np.float32 and np.count_nonzero(image.depth) > 100
        np.testing.assert_allclose(image.T_world_camera, t, atol=1e-6)
        image.depth[:] = 0
        assert world.capture_observation()['overhead'].depth.any()
        # Legacy robot publications are hash-bound and contain original absolute
        # mesh references. Materialize a portable test copy, never mutate them.
        import xml.etree.ElementTree as ET
        from roboeden_robot.config import local_path
        source=ROOT/'resources/robots/libero_panda/gripper_source.urdf'
        xml=ET.parse(source)
        for mesh in xml.iter('mesh'):
            mesh.set('filename',str(local_path(mesh.attrib['filename'],source.parent)))
        urdf=str(tmp_path/'gripper.urdf');xml.write(urdf)
        with pytest.raises(ValueError): world.load_articulation(ArticulationConfig(name='bad', urdf_path=urdf))
        assert 'bad' not in world.get_scene_state()['articulations']
        world.load_articulation(ArticulationConfig(name='gripper', urdf_path=urdf,
            initial_joints={'gripper0_finger_joint1':.04,'gripper0_finger_joint2':-.04}, T_world_root=transform(.8, .5), stiffness=1000))
        target = {'gripper0_finger_joint1':0., 'gripper0_finger_joint2':0.}
        world.set_joint_targets('gripper',target)
        world.step_simulation(240)
        s = world.get_scene_state()['articulations']['gripper']
        assert max(abs(v) for v in s['joints'].values()) < .002
        assert s['targets'] == target
        with pytest.raises(ValueError): world.set_joint_targets('gripper', {'gripper0_finger_joint1':1})
    world.close()
    with pytest.raises(RuntimeError): world.get_scene_state()


def test_bridge_shares_scene_and_invalidates_handles_on_reset():
    backend = PhysicsBackend(PhysicsConfig(image_width=64, image_height=64, default_scene=False))
    with SimulatorBridge(backend) as bridge:
        before = bridge.reset(seed=0)
        scene = backend.scene
        assert not scene.native.get_physx_system().config.enable_pcm
        scene.add_object(ObjectConfig(name='falling', T_world_object=transform(2)))
        initial = scene.get_scene_state()['objects']['falling']['T_world_object'][2][3]
        result = bridge.step(JointPositionCommand(np.r_[before.robot_state.joint_positions,1.]))
        after = scene.get_scene_state()
        assert after['objects']['falling']['T_world_object'][2][3] < initial
        assert after['sim_time'] == pytest.approx(result.observation.sim_time)
        assert 'robot' in after['articulations']
        assert all('T_world_camera' not in i.extras for i in result.observation.images)
        bridge.reset(seed=1)
        with pytest.raises(RuntimeError): scene.get_scene_state()
        assert backend.scene is not scene
        assert not backend.scene.native.get_physx_system().config.enable_pcm


def test_mesh_sphere_and_published_robot_config():
    backend = PhysicsBackend(PhysicsConfig(robot_dir=str(ROOT/'resources/robots/libero_panda'),
                                       image_width=64, image_height=64, default_scene=False))
    with SimulatorBridge(backend) as bridge:
        obs = bridge.reset(0)
        path = str(ROOT/'simulation_human/scenes/examples/objects/rubber_duck_bullet/duck.obj')
        backend.scene.add_object(ObjectConfig(name='mesh', shape='mesh', body_type='static',
            visual_mesh=path, collision_meshes=[path], scale=(.02,)*3, T_world_object=transform(.5, 1.)))
        backend.scene.add_object(ObjectConfig(name='ball', shape='sphere', radius=.03, T_world_object=transform(.7)))
        result = bridge.step(JointPositionCommand(np.r_[obs.robot_state.joint_positions,.9]))
        assert result.observation.robot_state.gripper_position > obs.robot_state.gripper_position
        assert {'mesh','ball'} <= backend.scene.get_scene_state()['objects'].keys()
