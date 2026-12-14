# Isolated SAM3D Backend Deployment

The main environment hosts MCP and SAM3; an isolated `roboeden-sam3d` environment hosts the SAM3D worker. Both install reconstruction functions; only the main environment installs MCP. Communication uses fixed-argument JSON and `python -I -m scene_assets_mcp.sam3d_backend.worker`, not arbitrary code.

## Installation and Resources

Follow the repository's [Complete Installation Guide](../../../../../../../docs/installation.md). Software inventories and weight sources are maintained only there:

```bash
python roboeden/tools/installation/install.py plan --profile sam3d
python roboeden/tools/installation/install.py install --profile sam3d
python roboeden/tools/installation/prepare_reconstruction_models.py --download
python roboeden/services/functions/manage_mcps.py check --stage reconstruction --run runs/install/reconstruction
```

SAM3D/DINOv2/meshoptimizer sources are restored from the pinned manifest. DINOv2 is explicitly loaded from `runtime/third_party/dinov2` with `source="local"` and `pretrained=False`; SAM3D checkpoints supply the backbone weights. `SCENE_ASSETS_DINOV2_SOURCE` can select an explicitly deployed alternative source directory, but missing code fails without falling back to the host Torch Hub cache. The Reconstruction allowlist mounts only the declared checkout, not the host cache. SAM3D/MoGe weights require authorization and SHA-256 verification before runtime, with no implicit downloads. Torch 2.5.1/cu121, CUDA build tools, and Kaolin/PyTorch3D/spconv/xformers remain separate from the main environment. Warp uses a pinned CUDA 12 wheel to avoid incompatibility between the default CUDA 13 wheel and the host driver. Installation scripts detect GPU architectures; cross-compilation requires explicit specification.

## Execution and Acceptance

The adapter in `sam3d_backend/pipeline.py` retains Gaussian and mesh decoding with per-stage CPU offloading, while disabling compile/layout optimizations and expensive texture postprocessing. CPU offloading is not quantization and does not guarantee success under arbitrary VRAM conditions. Export performs fixed decimation, UV unwrapping, and vertex-color-to-texture conversion.

`capabilities` and MCP discovery prove only path/protocol availability. For actual inference, run `tests/smoke_sam3d.py` through the production Reconstruction launcher with a fresh private HOME and network disabled, according to the installation guide, and inspect generated models and textured renders. A successful host-cache-assisted run is not isolated installation acceptance. GPU jobs use a serial lock; cancellation/timeouts terminate only their own process groups. Historical experiment results do not replace current validation.
