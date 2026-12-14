# SAPIEN development and acceptance

Distribution `roboeden-sapien 0.2.0`, implemented in `src/roboeden_sapien`.

- `config.py`: Pydantic input contracts, rigid transforms, and local resource validation.
- `scene.py`: synchronous scene lifecycle, native PhysX / Vulkan operations, SRDF, calibrated images, and diagnostic state.
- The package root exports Scene, four configuration types, CameraFrame, capabilities, and SceneVideoRecorder. There is no MCP, network worker, in-process background loop, or runtime compilation.

SAPIEN implements native simulation, convex loading, drives, contacts, and rendering. This package combines type checks, named registries, coordinate conversions, per-step compensation, and array copies. SceneConfig determines default world gravity; the simulator bridge manages default robot resources and control parameters. This package does not read global robot directories or weights.

Dependencies: Python 3.11+, SAPIEN 3.0.3, NumPy 1.x, SciPy, Pydantic 2. Linux x86_64 / NVIDIA Vulkan is the acceptance environment; PyTorch and CUDA compute libraries are not required. URDFs, textures, and collision meshes are caller-provided external resources and need not be included in the wheel. Actual perception and planning packages additionally require CUDA.

```bash
python -m pip install -e 'runtime/libraries/sapien[test]' -e runtime/libraries/simulator_bridge
python -m pytest -c pytest.ini runtime/libraries/sapien/tests -q
python -m pip wheel --no-deps --no-build-isolation runtime/libraries/sapien runtime/libraries/simulator_bridge -w runs/validation/roboeden-wheels
```

After installing wheels, run the README scene example outside the source directories and check import origins, gravity/contact behavior, cameras, and default bridge resources. Formal tests validate actual physics and Vulkan, not mock health checks. Experiments use a complete-robot entry point (historical/local experimental material, not distributed with the repository); experiments are not package runtime or test dependencies.

Changes affecting model joints, SRDF, or pixel conventions must also run the corresponding bridge regressions. Ground-truth camera world poses are diagnostic only; never insert CameraFrame diagnostic extrinsics into the bridge's public Observation. Check release ordering for shared native handles; callers must not retain and use old cameras or robots after close/reset.

Dependency authority is each package's pyproject.toml, the unified `roboeden/services/config/runtime-constraints.txt`, and the repository installation guide; package-local environment snapshots containing machine-specific paths are no longer maintained.

## Serializable scene inputs

`config.SceneDefinition` owns serializable component inputs and can build a new
`Scene`. The SAPIEN wrapper retains cloned
inputs for `get_scene_definition`; dynamic state belongs to `get_scene_state`.
Direct operations on `scene.native` are not representable by this declaration.
Common scene construction uses wrapper methods, preserving mesh scales, local
visual poses, robot root poses, joints and calibrated camera configuration.

`video.py` implements multiview MP4 and calibration recording, directly reusing Scene CameraFrames; it does not step the scene and looks up a local encoder only when a recorder is instantiated. See the [recording API](video.md) for the detailed contract.
