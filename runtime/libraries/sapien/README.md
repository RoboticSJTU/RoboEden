# RoboEden SAPIEN

Native SAPIEN + PhysX is the only simulator backend. The public scene type is `PhysicsScene`; `Scene` is an alias of the same type. PhysX handles object interactions, and RGB-D uses native SAPIEN rendering.

All new RoboEden SAPIEN scenes disable PhysX Persistent Contact Manifold (PCM) at construction and use legacy contact generation. This avoids a demonstrated contact-energy spike with reconstructed compound cup colliders. Use `create_native_scene()` instead of calling `sapien.Scene()` directly in low-level RoboEden diagnostics to keep the same policy. Existing scenes are not changed in place.

`roboeden-sapien` 0.2.0, Python 3.11+, namespace `roboeden_sapien`.
Provides synchronous scenes, box/sphere/mesh objects, source URDFs, joint targets, fixed/mounted cameras, physics stepping, and calibrated RGB-D. Requires SAPIEN 3.0.3 and a Vulkan rendering device; imports do not initialize the renderer.

```bash
python -m pip install -e runtime/libraries/sapien
```

```python
from roboeden_sapien import Scene, ObjectConfig, CameraConfig

with Scene() as scene:
    scene.add_object(ObjectConfig(name="cube", T_world_object=[
        [1,0,0,0], [0,1,0,0], [0,0,1,0.5], [0,0,0,1]]))
    scene.add_camera(CameraConfig(name="overhead", T_parent_camera=[
        [1,0,0,0], [0,-1,0,0], [0,0,-1,1.5], [0,0,0,1]]))
    scene.step_simulation(240)
    image = scene.capture_observation()["overhead"]
    print(image.rgb.shape, scene.get_scene_state()["sim_time"])
```

Control complete robots through the [simulator bridge](../simulator_bridge/README.md). `PhysicsBackend.scene` returns the same `Scene` instance for adding objects and diagnostic cameras; the bridge owns robot commands and stepping. Ground-truth camera poses are for scene diagnostics only; the perception pipeline uses [robot](../robot/README.md) to compute extrinsics from synchronized joints.

[API](docs/api.md) · [Development guide](docs/development.md)

Scenes can be saved as `SceneDefinition`; its `build(Scene)` and
`get_scene_definition()` expose the initial construction configuration, while `get_scene_state()` returns current state.

## Multiview video recording

`SceneVideoRecorder` captures RGB-D from the current scene or reuses captured CameraFrames, encodes selected cameras as MP4, and saves per-frame calibration. Recording does not advance physics time. Install the optional `video` dependency or use local FFmpeg; see the [recording API](docs/video.md).
