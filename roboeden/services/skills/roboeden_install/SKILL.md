---
name: roboeden-install
description: Install or restore all retained RoboEden dependencies from a clean Linux host: main environment, stage-specific Python/MCP packages, SAM3D, Blender, native robot toolchains, weights, stage isolation, and acceptance checks.
---

# Install RoboEden

Locate the repository root from this file's resolved path and read `AGENTS.md` and the [complete installation manual](../../../../docs/installation.md). Commands default to the repository root. Do not carry an activated ROS Python/PYTHONPATH into the environment.

## Release profiles
For the four original demos start with `install.py plan --profile planning`
and the matching install command. Reuse and verify separately obtained model
resources; never package weights or log credentials. Select `main sam3d blender`
only for full offline learning. Add `native` only for robot onboarding. Follow
the [public quick start](../../../../README.md#quickstart) and verify a real
short camera/action cycle, not merely package imports.

Use the same absolute `ROBOEDEN_ENV_ROOT` for installation, activation and diagnostics. The default is `$HOME/.local/share/roboeden/envs`. Both planning and main install the pinned CUDA 12 Warp wheel. Run `python roboeden/tools/installation/verify_installation.py --perception` after weight verification and inspect the planning kernel report against the [planning runtime](../../../../docs/dependencies.md#planning-runtime).

## Full installation order

1. **Inventory rather than overwrite**: check OS/CPU, GPU driver and Vulkan, disk, interpreters, existing sources/models, and active services. Preserve other environments, user MCPs, models, and robot releases.
2. **System prerequisites**: install the manual's system packages, Conda, CUDA build prerequisites, and Codex CLI. Let the user authenticate API/model access; do not record tokens. Check licenses and missing resources early rather than discovering inaccessible weights at the end.
3. **Generate the plan**: run `python roboeden/tools/installation/install.py plan --profile all`. `roboeden/services/config/install.toml` is the complete software inventory. Full installation includes `main sam3d blender native`, not merely the minimum environment for the bundled FR3. Create a new task-owned evidence directory; do not reuse old acceptance results.
4. **Install to plan**: on a new host run `install.py install --profile all --output <new-evidence-directory>`; for existing environments install only needed profiles/missing items, without upgrading shared services under the guise of installation. The main installation includes the declared `pycocotools` SAM3 mask dependency and `xmltodict` Foam parser dependency; do not rely on packages incidentally present in another environment. Keep the Torch 2.7.1 main environment separate from Torch 2.5.1 SAM3D. The Blender profile must install the MCP package, Blender executable, matching addon, Xvfb, and deployment configuration together; standalone bpy is for format conversion only. If Xvfb is absent, the installer extracts and installs it without sudo; do not require the user to add dependencies later. Keep Foam/Cricket in their own environments. The grasping network extra includes upstream GraspGenX `serve` dependencies: `from_sweep_volume` imports its serving package even for local in-process inference; verify `msgpack`, `msgpack_numpy` and `zmq` rather than relying only on lazy geometry tests.
   Reconstruction also requires **cuacd==0.1.0 in main Python**, declared by the reconstruction
   `simulation` extra. For an existing main environment missing only this package,
   run `python -m pip install 'cuacd==0.1.0'` and `python -m pip check`, without
   upgrading unrelated packages. Official wheels need an NVIDIA GPU/driver, but
   CuACD itself needs no toolkit build, PyTorch, OptiX or weights. Follow the
   [CuACD installation and smoke procedure](../../../../docs/release-validation.md#reconstruction-cuacd-collision-generation).
5. **Complete resources**: verify or download pinned SAM3, GraspGenX, SAM3D, and MoGe; restore pinned upstream sources and native tools. SAM3D also needs the explicit, commit-pinned `runtime/third_party/dinov2` checkout: restore/check it with `bootstrap_sources.py --only dinov2 [--check]`, even when reusing an auxiliary environment. The adapter loads local DINO code with separate pretrained downloads disabled; DINO weights come from the SAM3D checkpoints. A host Torch Hub cache is not an installed dependency. Reuse verified models through links; do not regenerate spheres or overwrite published robots. For new robots read [roboeden_add_robot](../roboeden_add_robot/SKILL.md).
6. **Deploy by stage**: generate stage-specific MCP profiles rather than globally loading every MCP. Run production agents through the isolated launcher. Start recording source scenes/simulated humans separately; do not attach them to production stages. Reconstruction requires a Blender deployment; the editor uses the stage allowlist and private display/network, not the host desktop.
7. **Layered acceptance**: doctor/pip check → wheels/protocols → actual SAPIEN RGB-D, native planning/grasping, and SAM3 → independent SAM3D/conversion/GUI/new-robot toolchains. Run actual SAM3D generation through the production Reconstruction launcher with a fresh private HOME, network disabled, and only declared sources/models mounted. A host smoke or MCP discovery alone cannot establish this closure. Do not mount the host Torch Hub cache or enable network to bypass a missing dependency. Use task-owned `--output` directories for conversion/native smokes. Use maintained minimal repository examples, not historical task successes in place of current acceptance. Blender must pass [actual MCP editing acceptance](../../mcps/blender/README.md#actual-acceptance), not merely bpy import or MCP tool discovery. See [release validation](../../../../docs/release-validation.md#stage-services) for commands and scope.
   Exercise `roboeden/stages/scene_replication/reconstruction/functions/scene_assets/tests/smoke_collision.py`
   with a new task-owned output, then through the production Reconstruction launcher.
   Inspect actual CuACD GPU generation and PhysX cooking results, not only import
   discovery. Its synthetic fixtures never replace source-scene, historical or
   robot collision resources. No robot/task success follows from this smoke.

Preserve logs and explicitly identify missing items immediately on failure. Do not hide missing dependencies with `--no-deps`, or claim GPU/task/hardware success from tool discovery alone. `--no-deps` is permitted only for source relocation with already-verified dependencies or a specifically isolated upstream SAM3D compatibility installation.

Deliver the actual interpreter, installed profiles, weight/source verification, tests actually passed, and unverified items. Claiming “clean installation fully verified” requires execution records from a clean environment; relocating local editable installations does not qualify.
