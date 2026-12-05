"""Run only inside the same constrained filesystem as the requesting stage."""
import os
import bpy
import addon_utils
addon_utils.enable('blender_mcp',default_set=True,persistent=True)
import blender_mcp
bpy.context.preferences.addons['blender_mcp'].preferences.telemetry_consent=False
server=blender_mcp.BlenderMCPServer(host='127.0.0.1',port=int(os.environ.get('BLENDER_PORT','9876')))
server.start()
bpy.types.blendermcp_server=server
bpy.context.scene.blendermcp_server_running=server.running
