#!/usr/bin/env python3
"""Real Blender MCP roundtrip; run inside a dedicated reconstruction sandbox."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def check(deployment, output):
    import trimesh
    output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[4]
    params=StdioServerParameters(command=sys.executable,args=['-I','-B',str(Path(__file__).with_name('launch.py')),
        '--deployment',str(deployment),'--run',str(output/'editor'),'--headless'],env=dict(os.environ))
    async with asyncio.timeout(120):
        async with stdio_client(params) as (read,write):
            async with ClientSession(read,write) as client:
                await client.initialize()
                names={x.name for x in (await client.list_tools()).tools}
                assert {'execute_blender_code','get_scene_info'} <= names
                query=await client.call_tool('get_scene_info',{});assert not query.isError,query
                code=f'''import bpy,json
from pathlib import Path
assert not Path({str(root/'simulation_human')!r}).exists()
assert not Path({str(root/'roboeden/simulation')!r}).exists()
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
bpy.ops.mesh.primitive_cube_add(size=0.1)
obj=bpy.context.object
obj.scale=(1.0,2.0,1.0)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
bpy.ops.wm.save_as_mainfile(filepath={str(output/'edited.blend')!r})
bpy.ops.export_scene.gltf(filepath={str(output/'edited.glb')!r},export_format='GLB')
print(json.dumps(dict(version=bpy.app.version_string,dimensions=list(obj.dimensions))))
'''
                (output/'edit.py').write_text(code)
                result=await client.call_tool('execute_blender_code',{'code':code});assert not result.isError,result
                (output/'mcp_result.json').write_text(result.model_dump_json(indent=2))
    mesh=trimesh.load(output/'edited.glb',force='scene').to_mesh()
    extents=sorted(mesh.extents)
    assert all(abs(x-y)<1e-6 for x,y in zip(extents,[.1,.1,.2])),extents
    report=dict(status='passed',protocol=True,mcp_edit_export=True,independent_reload=True,
                private_world_hidden=True,extents=extents,scope='Installation smoke, not reconstruction/task validation')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--deployment',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    asyncio.run(check(a.deployment.resolve(strict=True),a.output.absolute()))
if __name__=='__main__':main()
