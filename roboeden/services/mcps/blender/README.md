# Blender Editing MCP

Required for reconstruction model edits; standalone bpy/trimesh repair cannot replace MCP editing. Pure format conversion still uses asset-conversion.

## Installation

The `roboeden-install` `blender` profile installs bpy 4.2.23 (format conversion), mcp-for-blender 2.2.4, Blender 4.5.1, matching addon, Xvfb, and `deployment.json` together. It does not change user-default Blender settings or global MCP configuration.

`install.py --directory <deployment-directory>` verifies/downloads Blender and copies the bundled addon. An existing executable may be supplied with `--blender "$BLENDER_BINARY"`. Existing Xvfb is preferred; on Ubuntu without Xvfb, APT downloads `xvfb/xserver-common/libxfont2` and extracts them into the deployment directory without sudo or system changes. Package hashes and dynamic dependencies are checked; failures are explicit. `--xvfb "$XVFB_BINARY"` is also supported.

## Stage Deployment

Pass the same `--blender-deployment "$ROBOEDEN_BLENDER_DEPLOYMENT"` when generating the MCP profile and launching Reconstruction. Reconstruction profile generation rejects a missing parameter. Deployment resources are mounted read-only; models are written under the current run.

`launch.py --headless` means no desktop window: Blender still runs its GUI on dedicated Xvfb, not `blender -b`, which does not support the addon command loop. GUI, addon, and stdio MCP inherit Reconstruction's file allowlist; private networking and `/tmp` isolate TCP/X11 without connecting to an existing host editor. Shutdown closes only owned processes. This entry point runs only inside the reconstruction launcher.

One editor per instance at a time; the lead agent assigns time slots. Save state and edit independent candidates. Record source hashes, MCP calls, bpy code, and new hashes; preserve coordinates/units and textures. If MCP is unavailable, pause repairs rather than bypassing it. Independently render exports in SAPIEN and recheck affected geometry/physics properties.

## Actual Acceptance

Run from the repository root in the main Python environment. `RUN` must be a dedicated new test directory; do not mount recordings or source scenes:

```bash
RUN="$PWD/runs/reconstruction/blender-install-check"
DEPLOY="${ROBOEDEN_ENV_ROOT:-$HOME/.local/share/roboeden/envs}/../blender/deployment.json"
python roboeden/services/functions/launch_stage.py --run "$RUN" --blender-deployment "$DEPLOY" reconstruction -- \
  python "$PWD/roboeden/services/mcps/blender/smoke.py" --deployment "$DEPLOY" --output "$RUN/evidence"
```

This actually queries MCP → creates/edits → exports `.blend`/GLB → independently loads the result, and confirms source-scene invisibility. Installation or tool discovery alone is not acceptance, nor reconstruction/task success.
