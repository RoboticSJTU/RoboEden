"""Opt-in real MCP + SAM3 + SAM 3D integration. Uses a one-object inventory fixture, not scene reconstruction."""
import argparse,asyncio,json,os,sys,uuid
from pathlib import Path
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

def payload(result):
    if result.isError:raise RuntimeError(str(result.content))
    return result.structuredContent or json.loads(''.join(x.text for x in result.content if x.type=='text'))

async def main(args):
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
    run=uuid.uuid4().hex;objects=root/'runs'/run/'pipeline/objects';objects.mkdir(parents=True)
    (objects/'objects.json').write_text(json.dumps({'objects':[{'id':'fixture_object'}]}))
    env=dict(os.environ,SCENE_ASSETS_HOME=str(root));env.pop('PYTHONPATH',None)
    async with stdio_client(StdioServerParameters(command=sys.executable,args=['-I','-m','roboeden_scene_assets_mcp.server'],env=env)) as (read,write):
        async with ClientSession(read,write) as client:
            await client.initialize()
            async def call(name,data):return payload(await client.call_tool(name,data))
            async def wait(job):
                for _ in range(900):
                    state=await call('get_job',{'job_id':job['job_id']})
                    if state['status'] not in ('queued','running'):
                        if state['status']!='succeeded':raise RuntimeError(str(state))
                        return state['result']
                    await asyncio.sleep(2)
                raise TimeoutError(job)
            cap=await call('capabilities',{})
            seg_job=await call('start_object_segmentation',dict(run_id=run,object_id='fixture_object',image_path=str(Path(args.image).resolve()),prompt=args.prompt,source_frame=args.source_frame))
            seg=await wait(seg_job)
            # Explicit fixture mask selection; no score-based auto-selection.
            if len(seg['candidates'])!=1:raise RuntimeError('Fixture needs visual mask choice; inspect persisted candidates before generation')
            job=await call('start_sam3d_generation',dict(run_id=run,object_id='fixture_object',segmentation_job_id=seg_job['job_id'],mask_index=0,
                selection_reason='Caller-provided, visually reviewed single-object installation fixture; not task evidence'))
            result=await wait(job)
            import trimesh
            mesh=trimesh.load(result['mesh'],force='mesh',process=False)
            assert mesh.visual.kind=='texture' and mesh.visual.material.baseColorTexture is not None
            assert abs(result['postprocess']['simplification']['actual_factor']-10)<.01
            attempts=await call('get_model_attempts',dict(run_id=run,object_id='fixture_object'))
            assert len(attempts['generations'])==1
            record=dict(protocol=True,actual_sam3=True,actual_sam3d=True,fixed_10x_uv=True,
                fixture_inventory_only=True,run_id=run,segmentation_job=seg_job,generation_job=job,result=result)
            (root/'integration.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
            print(json.dumps(record),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['image','prompt','source-frame','output']:p.add_argument('--'+key,required=True)
    asyncio.run(main(p.parse_args()))
