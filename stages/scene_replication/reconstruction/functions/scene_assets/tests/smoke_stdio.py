"""Current read-only MCP discovery; model editing belongs to Blender MCP."""
import asyncio,json,os,sys,tempfile
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    with tempfile.TemporaryDirectory(prefix='scene-assets-smoke-') as temp:
        env=dict(os.environ,SCENE_ASSETS_HOME=temp);env.pop('PYTHONPATH',None)
        async with stdio_client(StdioServerParameters(command=sys.executable,args=['-I','-m','roboeden_scene_assets_mcp.server'],env=env)) as (read,write):
            async with ClientSession(read,write) as client:
                await client.initialize();names={t.name for t in (await client.list_tools()).tools}
                assert {'prepare_agent_bundle','inspect_mesh','get_job','cancel_job','capabilities','start_collision_generation'} <= names
                assert not {'start_mesh_repair','start_demo_capture','start_report'} & names
                cap=await client.call_tool('capabilities',{});assert not cap.isError
                data=json.loads(next(x.text for x in cap.content if x.type=='text'))
                assert data['collision_generation']['backend']=='cuacd' and data['collision_generation']['profile']=='default'
                assert (await client.call_tool('inspect_mesh',{'mesh_path':'relative-missing.glb'})).isError
                print(json.dumps({'protocol_ok':True,'non_blender_edit_tool_removed':True,'tools':sorted(names)}))
if __name__=='__main__':asyncio.run(main())
