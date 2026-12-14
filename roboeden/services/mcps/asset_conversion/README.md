# Asset Conversion MCP

A local model-conversion service independent of the simulator, using the official MCP Python SDK (tested 1.30.0) and stdio transport. The MCP server imports no `bpy` or SAPIEN. Each conversion launches an independent Blender worker to avoid graphics-library conflicts and failure propagation. No ports or persistent background renderer are needed.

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

Use the [offline learning installation](../../../../docs/installation.md#2-install-the-software).
The [stage launcher](../../../../docs/release-validation.md#stage-services) configures
the server for reconstruction. For a standalone client, see [mcp.json](mcp.json).
The stdio server waits for requests on standard input.

For standalone installation, use Python 3.11 and set `ASSET_CONVERTER_PYTHON`
to the interpreter containing `bpy==4.2.23`.

```bash
python -m pip install -e roboeden/services/mcps/asset_conversion
export ENV_ROOT="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}"
export ASSET_CONVERTER_PYTHON="$ENV_ROOT/roboeden-blender/bin/python"
export ASSET_CONVERTER_OUTPUT_DIR="$PWD/runs/support/asset_conversion/converted"
```

## Validation

```bash
# Run from the repository root.
source roboeden/tools/installation/activate.sh
python roboeden/services/mcps/asset_conversion/tests/smoke_stdio.py --output runs/support/asset_conversion/acceptance
```

Tests cover actual MCP initialization, tool discovery, conversion of a basic repository OBJ asset, GLB inspection, Unicode/space-containing paths, refusal to overwrite results, missing-file errors, and corrupt-file errors. Records are written to `mcp_test_results.json` under the selected new `--output` directory. Omit the option to allocate a unique directory under `runs/support/`; existing result records are never overwritten.

The official Blender 4.2.23 cp311 wheel incorrectly labels itself cp39 internally. In the Blender environment, run `python roboeden/tools/installation/repair_bpy_metadata.py` to verify the actual version and repair tags while retaining originals, then run `python -m pip check`. USD/Collada may crash during shutdown. After synchronous export and metadata writes finish, the worker uses `os._exit(0)`; the service itself follows the normal MCP lifecycle.
