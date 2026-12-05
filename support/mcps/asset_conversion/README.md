# Asset Conversion MCP

See the [MCP entry point](../../../docs/architecture.md) for shared installation, client configuration, and service selection.

A local model-conversion service independent of the simulator, using the official MCP Python SDK (tested 1.30.0) and stdio transport. The MCP server imports no `bpy`, SAPIEN, or LIBERO. Each conversion launches an independent Blender worker to avoid graphics-library conflicts and failure propagation. No ports or persistent background renderer are needed.

The [installation guide](../../../docs/installation.md) and management script handle installation and local client configuration. Example configuration does not mean a service is registered on a new machine; generated mcp.json is not committed to Git.

## Tools

| Tool | Parameters | Purpose |
|---|---|---|
| `supported_formats` | None | Query formats, Blender path, default output location, and limitations |
| `convert_model` | `source`, optional `destination`, `timeout_seconds=120` | Convert to GLB in a separate process; return paths, texture statistics, SHA-256, duration, warnings, and log location |
| `inspect_glb` | `path` | Inspect GLB container, mesh/material/image counts, texture references, and hashes |

Input paths must be existing local absolute paths. Output supports only `.glb` and cannot overwrite existing files. Omitting `destination` generates a unique filename. Calls run sequentially to bound Blender memory use. Both success and failure retain `.conversion-*/blender.log`. MCP stdout carries only protocol messages; Blender output goes to logs. Timeout/cancellation terminates the worker.

Accepted formats: `.blend/.usd/.usda/.usdc/.usdz/.fbx/.dae/.obj/.stl/.ply/.gltf/.glb`. **Actual end-to-end tests cover textured BLEND, USDC, OBJ, and FBX samples**; accepting a format does not guarantee compatibility with all files/extensions.

Example (`convert_model`; the caller fills placeholders using `Path(...).resolve()` on repository-relative paths; JSON itself does not expand variables):

```json
{
  "source": "<resolved source path>",
  "timeout_seconds": 120
}
```

Key returned fields:

```json
{
  "success": true,
  "output_path": "<resolved output path>",
  "blender_version": "4.2.23",
  "output_up_axis": "Y",
  "normalization_applied": false,
  "inspection": {
    "meshes": 1,
    "base_color_textured_materials": 1,
    "embedded_images": 1
  },
  "missing_source_images": [],
  "log_path": "<resolved log path>"
}
```

Invalid inputs use MCP `isError`; converter failures/timeouts return `success=false` and diagnostics. Agents must check both before importing models.

Conversion uses Blender's format coordinate/unit semantics and glTF Y-up. It does not deliberately center/scale models or guarantee correct source units. It generates no collision geometry, URDF joints, or camera calibration. Texture-reference counts do not prove pixel-level material equivalence; procedural materials, complex nodes, and transparency may need baking. Missing STL textures are not recovered automatically. Existing external texture paths must be accessible; missing ones appear in `missing_source_images`. `.blend` script auto-execution is disabled.

## Installation and Startup

Launch in the Python environment where the service is installed:

```bash
"$(command -v python)" -I -m asset_conversion_mcp.server
```

This is a stdio service; waiting for MCP messages after manual launch is normal. For migration, install in any Python ≥3.11 environment:

```bash
python -m pip install -e support/mcps/asset_conversion
```

Also provide a Python 3.11 environment containing `bpy==4.2.23`, and set:

```bash
export ENV_ROOT="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}"
export ASSET_CONVERTER_PYTHON="$ENV_ROOT/roboeden-blender/bin/python"
export ASSET_CONVERTER_OUTPUT_DIR="$PWD/runs/support/asset_conversion/converted"
```

Codex registration example (use actual paths from the current environment):

```bash
codex mcp add asset-conversion \
  --env ASSET_CONVERTER_PYTHON="$ASSET_CONVERTER_PYTHON" \
  --env ASSET_CONVERTER_OUTPUT_DIR="$ASSET_CONVERTER_OUTPUT_DIR" \
  -- "$(command -v python)" -I -m asset_conversion_mcp.server
codex mcp get asset-conversion --json
```

Registration and `tool_timeout_sec` follow the [official OpenAI MCP documentation](https://learn.chatgpt.com/docs/extend/mcp?surface=cli). See the [official Python SDK](https://github.com/modelcontextprotocol/python-sdk).

## Validation

```bash
# Run from the repository root.
source support/functions/activate.sh
python support/mcps/asset_conversion/tests/smoke_stdio.py --output runs/support/asset_conversion/acceptance
```

Tests cover actual MCP initialization, tool discovery, conversion of a basic repository OBJ asset, GLB inspection, Unicode/space-containing paths, refusal to overwrite results, missing-file errors, and corrupt-file errors. Records are written to `mcp_test_results.json` under the selected new `--output` directory. Omit the option to allocate a unique directory under `runs/support/`; existing result records are never overwritten.

The official Blender 4.2.23 cp311 wheel incorrectly labels itself cp39 internally. In the Blender environment, run `python support/functions/repair_bpy_metadata.py` to verify the actual version and repair tags while retaining originals, then run `python -m pip check`. USD/Collada may crash during shutdown. After synchronous export and metadata writes finish, the worker uses `os._exit(0)`; the service itself follows the normal MCP lifecycle.
