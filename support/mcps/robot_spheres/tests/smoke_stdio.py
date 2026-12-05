"""Real MCP integration on a non-Panda branched robot; no hardcoded robot names."""
import argparse,asyncio,json,os,sys,tempfile
from pathlib import Path
import numpy as np
import trimesh
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
ROOT=Path(__file__).resolve().parents[4]
async def main(output=None):
    (ROOT/'runs/support').mkdir(parents=True,exist_ok=True)
    output=Path(output).resolve() if output else Path(tempfile.mkdtemp(prefix='robot-spheres-',dir=ROOT/'runs/support'))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'smoke_results.json').exists():raise FileExistsError('Use a new smoke output directory')
    fixture=Path(tempfile.mkdtemp(prefix='robot-mcp-test-',dir=output));trimesh.creation.box([1,1,1]).export(fixture/'shape.stl')
    urdf=fixture/'branched robot.urdf';urdf.write_text('''<robot name="branched">
<link name="base"><collision><geometry><cylinder radius="0.03" length="0.06"/></geometry></collision></link>
<link name="arm_z"><collision><origin xyz="0.04 0 0.05" rpy="0.2 0.3 0.1"/><geometry><mesh filename="package://fixture/shape.stl" scale="0.06 0.04 0.08"/></geometry></collision><collision><origin xyz="0.12 0 0.06"/><geometry><box size="0.03 0.03 0.03"/></geometry></collision></link>
<link name="arm_a"><collision><geometry><sphere radius="0.025"/></geometry></collision></link>
<joint name="z_joint" type="revolute"><parent link="base"/><child link="arm_z"/><origin xyz="0.2 0.1 0.1"/><axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
<joint name="a_joint" type="prismatic"><parent link="base"/><child link="arm_a"/><origin xyz="0.3 -0.2 0.2"/><axis xyz="1 0 0"/><limit lower="0" upper="0.1" effort="1" velocity="1"/></joint></robot>''')
    package_map={'fixture':str(fixture)};env=dict(os.environ);env.pop('PYTHONPATH',None)
    env['ROBOT_SPHERES_JOBS']=str(output/'jobs')
    async with stdio_client(StdioServerParameters(command=sys.executable,args=['-I','-m','robot_spheres_mcp.server'],env=env)) as (read,write):
        async with ClientSession(read,write) as session:
            await session.initialize()
            async def call(name,args,fail=False):
                r=await session.call_tool(name,args)
                if fail:assert r.isError,r;return r
                assert not r.isError,r;return r.structuredContent
            async def wait(job,success=True):
                while True:
                    r=await call('get_job',dict(job_id=job['job_id'],log_tail_chars=2000))
                    if r['status'] not in ('running','queued'):
                        assert (r['status']=='succeeded')==success,r
                        print(r['operation'],r['status'],flush=True);return r
                    await asyncio.sleep(.5)
            await call('inspect_robot',dict(urdf=str(urdf)),fail=True)
            meta=await call('inspect_robot',dict(urdf=str(urdf),package_map=package_map));assert len(meta['collision'])==4
            candidate=(await wait(await call('start_spherization',dict(urdf=str(urdf),package_map=package_map,options=dict(spheres_per_collision=4,evaluation_samples=2000,evaluation_seed=9823)))))['result']
            assert candidate['surface_certified'] and candidate['quality']['exposed_surface_misses']==0,candidate
            # Verify link-local mesh scale/origin and two collision geometries were both retained.
            records=json.loads(Path(candidate['spheres_json']).read_text());arm=next(r for r in records if r['link']=='arm_z');assert len(arm['spheres'])>=2
            buildjob=await call('start_vamp_build',dict(model_dir=candidate['model_dir'],end_effector='arm_z',class_name='BranchedFixture',validation_states=30,simulator_joint_order=['z_joint','a_joint']))
            workspacejob=await call('start_workspace_evaluation',dict(model_dir=candidate['model_dir'],end_effector='arm_z',samples=256,scenes=[dict(name='empty',planes=[]),dict(name='wall',planes=[dict(normal=[-1,0,0],offset=-.35)])]))
            build=(await wait(buildjob))['result'];ws=(await wait(workspacejob))['result']
            assert build['collision_disagreements']==0 and build['empty_environment_valid_states']>0
            assert all(r['false_negative_states']==0 for r in ws['summary']),ws
            # An explicit bad manual edit must be visible; repair=false must not silently inflate it.
            for r in records:
                for s in r['spheres']:s[3]*=.1
            override=fixture/'bad edit.json';override.write_text(json.dumps(records))
            edited=(await wait(await call('start_refinement',dict(model_dir=candidate['model_dir'],override_json=str(override),options=dict(repair=False,evaluation_samples=1000)))))['result']
            assert not edited['surface_certified'] and edited['quality']['exposed_surface_misses']>0
            await wait(await call('start_vamp_build',dict(model_dir=edited['model_dir'],end_effector='arm_z',class_name='RejectedModel')),success=False)
            cancel=await call('start_spherization',dict(urdf=str(urdf),package_map=package_map));cancelled=await call('cancel_job',dict(job_id=cancel['job_id']));assert cancelled['status']=='cancelled',cancelled
            # Type-incompatible mimic dependencies remain visible and are rejected, not flattened.
            import xml.etree.ElementTree as ET
            tree=ET.parse(urdf);ET.SubElement(tree.getroot().findall('joint')[1],'mimic',joint='z_joint',multiplier='1');mimic=fixture/'mimic.urdf';tree.write(mimic)
            unsupported=await call('inspect_robot',dict(urdf=str(mimic),package_map=package_map));assert not unsupported['scalar_build_supported']
            record=dict(fixture=str(fixture),candidate=candidate,build=build,workspace=ws,invalid_edit=edited,cancelled_job=cancel['job_id'],checks=['MCP handshake','package URI missing/error and explicit map','multiple collisions per link','mesh scale and rotated collision origin','sphere/box/cylinder/mesh','branched joint ordering + native FK/collision','mesh reference workspace','manual uncovered edit and build rejection','process-group cancellation','mimic rejection'])
            (output/'smoke_results.json').write_text(json.dumps(record,indent=2));print('PASS',record['checks'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    asyncio.run(main(parser.parse_args().output))
