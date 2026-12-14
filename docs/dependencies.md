# Dependencies and distribution boundaries

The complete software inventory is maintained in [install.toml](../roboeden/services/config/install.toml); see [installation](installation.md) for setup and [release validation](release-validation.md) for acceptance tests.

- Git retains maintained source, required tests, the published robot/native hash closure, four original simulated worlds, five deployment packs, and licenses.
- Restore weights in `runtime/resources/models` from pinned sources and hashes; weights are not committed. Restore downloaded third-party sources through [sources.json](../runtime/third_party/sources.json). Modified VAMP source is distributed directly and must not be overwritten by upstream.
- Write ignored runtime data to `runs/`. Environments, download/build caches, and backups must not become implicit runtime dependencies.
- Offline workers do not mount `roboeden/simulation/`; information passes only through public observations, recordings, and reconstructed deliveries.
- The release contains the FR3 robot.
- Every local Python package can build its own wheel. Wheel installation does not include NVIDIA drivers, licensed models, published native robot resources, or real-robot drivers.

## Planning runtime

The planning and main profiles use Torch 2.7.1 and torchvision 0.22.1 for CUDA 12.6, PyTorch Kinematics 0.10.0, the CUDA 12 build of Warp 1.19.0 verified by SHA-256, and `roboeden-pointcloud` 0.1.3. The action tools and the published packs use the same pointcloud visibility code. Keep the whole checkout together. No separate cuRobo repository is required. Warp caches kernels on first use and requires a writable user cache.

The checkout supplies the FR3 VAMP binding, drawer and gripper libraries, x86-64 coverage and projection kernels, and SM 8.9 CUDA geometry and fusion kernels. The latter use the Torch or native paths on other GPU architectures. The FR3 check exercises the installed binding, a Warp contact query, the simulator, pointcloud projection and grasp generation. Inspect `planning_kernels` in its JSON report. Coverage and projection should be available on the supported CPU. Geometry and fusion should also be available on SM 8.9. For an explicit rebuild of the four optional kernels on the supported build host, use C++20 and CUDA 12.6 with `NVCC=/usr/local/cuda-12.6/bin/nvcc bash roboeden/tools/installation/build_planning_kernels.sh`. Rebuilding the FR3 binding also requires a matching drawer binary and publication receipts. Do not mix binaries across robot releases.

## Profile inventory

| Profile | Complete contents |
|---|---|
| `planning` | CLI, official pack dependencies, simulator, robot, grasping, pointcloud, runtime, SAM3, GraspGenX and segmentation |
| `main` | Torch 2.7.1 / torchvision 0.22.1 cu126, SAPIEN 3.0.3, NumPy 1.26.4; eight shared libraries and the reconstruction perception package, capture functions/MCP, reconstruction functions/MCP, Stage 3 action_tools/library_mcp, asset_conversion/robot_spheres MCP, SAM3/GraspGenX, and direct dependencies of retained workflows |
| `sam3d` | Separate Torch 2.5.1 / torchvision 0.20.1 / torchaudio 2.5.1 cu121; CUDA toolkit, pinned SAM3D source, Kaolin/PyTorch3D/spconv/xformers, MoGe/utils3d/gsplat, Open3D/xatlas/meshoptimizer, and reconstruction worker |
| `blender` | Separate bpy 4.2.23 converter; mcp-for-blender 2.2.4; checksum-verified Blender GUI 4.5.1 download, matching addon, dedicated Xvfb, and deployment.json; independent configuration that does not occupy existing editing sessions |
| `native` | Conda native environment, pinned Foam/Cricket/Coal, and build dependencies; supports generating/validating models from new URDFs. Built-in robots need no recompilation for runtime use, but complete installation includes this development chain |

Sources are pinned in [sources.json](../runtime/third_party/sources.json). Modified VAMP is distributed directly; see [sources and build](../runtime/third_party/robot_spheres/README.md) for the native toolchain.

SAM3 inference requires `pycocotools`; Foam generation requires `xmltodict`. Their owning packages declare these dependencies, and `runtime-constraints.txt` pins the tested versions. Package metadata checks alone do not exercise these import paths; actual acceptance remains required.

SAM3D's DINOv2 code is a separate pinned source checkout, restored by the main/SAM3D plans and readable only by the reconstruction worker. The adapter explicitly sets local-source loading and disables separate pretrained-weight downloads; SAM3D checkpoints already contain the DINO parameters. Neither a populated host Torch Hub cache nor a network connection substitutes for this deployment. Reused auxiliary environments must also have the declared source restored and checked.

SAM3D upstream requirements mix training/cloud/notebook dependencies; do not run `pip install .` in the main environment. The worker explicitly loads pinned source. Actual inference dependencies are maintained in [sam3d-requirements.txt](../roboeden/stages/scene_replication/reconstruction/functions/scene_assets/scripts/sam3d-requirements.txt) and installation scripts; MoGe/utils3d declared dependencies must also be satisfied. `TORCH_CUDA_ARCH_LIST` detects actual GPUs by default. Explicitly set it for cross-compilation; do not assume 8.9. The installer runs `pip check` without ignoring errors. Kaolin's Warp dependency is pinned to a checksum-verified CUDA 12 wheel to avoid a default distribution requiring newer drivers, following [NVIDIA installation guidance](https://nvidia.github.io/warp/v1.18/user_guide/installation.html).

To reuse a downloaded GUI, run `roboeden/services/mcps/blender/install.py --directory ... --blender "$BLENDER_BINARY"` in Blender Python. `bpy` performs format conversion only; mesh editing must use Blender MCP. Prefer system Xvfb. If absent, the installer downloads APT packages and unpacks them into the deployment directory without sudo or system changes, retaining package hashes and dynamic-dependency checks. Use `--xvfb` for an existing executable. On non-APT systems, install Xvfb first.

## Troubleshooting

The installer records each installation under `runs/install/`. After correcting a failed download or build, rerun the affected profile with a new output path. Existing prefixes are reused. Keep local source changes intact and resolve checkout mismatches before retrying.

- **Dependency conflicts.** Check the active prefix with `which python` and run `python -m pip check` there. Keep the main, SAM3D and Blender environments separate.
- **Model access or hash mismatch.** Confirm the account has access, check the revision and verify the downloaded files against the recorded hashes.
- **CUDA or Vulkan failure.** Check driver support, GPU visibility and the Vulkan ICD. For extensions, check the CUDA toolkit, compiler and GPU architecture. A shared host may have active workloads.
- **Robot binary mismatch.** Preserve the published files and receipts. Check [robot selection](robot-selection.md) and use the [onboarding toolchain](../roboeden/services/skills/roboeden_add_robot/SKILL.md) for a new target.
- **Isolation failure.** Verify that `bwrap` works. Use the [stage launcher](release-validation.md#stage-services) and keep the original world private.
- **Codex or planner startup.** Check that the full CLI includes `codex-code-mode-host` and `codex-exec-server`. Remove conflicting Code Mode overrides for stage agents. Check app-server availability, the selected backend, authentication and model catalog. Keep the planner restricted to its approved robot MCP tools.

For full installation by an agent, see the [installation skill](../roboeden/services/skills/roboeden_install/SKILL.md).
