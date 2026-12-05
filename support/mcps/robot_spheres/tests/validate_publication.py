"""Validate final paths/hashes, SAPIEN loading/FK, and the actual registered MCP configuration."""
import asyncio,json,os,sys,tomllib
from pathlib import Path
import numpy as np
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from roboeden_sapien import create_native_scene
from robot_spheres_mcp.model import Model,digest
ROOT=Path(__file__).resolve().parents[4];robotdir=ROOT/'resources/robots/libero_panda';results=[]
for stem in ['robot','gripper']:
    meta=json.loads((robotdir/(stem+'_vamp.json')).read_text())
    expected=meta['validation']['spheres']
    assert digest(meta['header'])==meta['header_sha256']==digest(meta['vamp_header'])
    assert digest(meta['spheres_json'])==meta['spheres_sha256']
    assert digest(meta['sphere_urdf'])==meta['sphere_urdf_sha256']
    records=json.loads(Path(meta['spheres_json']).read_text());assert sum(len(r['spheres']) for r in records)==expected
    source=Model(meta['source_urdf']);scene=create_native_scene();loader=scene.create_urdf_loader();loader.fix_root_link=True;art=loader.load(meta['sphere_urdf']);assert art is not None
    names=[j.name for j in art.get_active_joints()];kernel=meta['joint_order']['kernel_joint_order'];assert set(names)==set(kernel)
    rng=np.random.default_rng(4613);error=0
    for _ in range(20):
        q={j['name']:float(rng.uniform(j['lower'],j['upper'])) for j in source.active};art.set_qpos([q[n] for n in names]);ts=source.fk(q)
        for link in art.get_links():error=max(error,float(np.abs(link.pose.to_transformation_matrix()-ts[link.name]).max()))
    assert error<2e-5,error
    results.append(dict(stem=stem,spheres=expected,sapien_joint_order=names,kernel_joint_order=kernel,sapien_fk_max_error=error,states=20,root=source.root,header_sha256=meta['header_sha256']))
    del art,scene
full=json.loads((robotdir/'robot_spheres.json').read_text());original=json.loads((robotdir/'robot_vamp_build/model/spheres.json').read_text());assert {r['link']:r['spheres'] for r in full}=={r['link']:r['spheres'] for r in original}
grip=json.loads((robotdir/'gripper_spheres.json').read_text());assert all(r['spheres']==next(x['spheres'] for x in full if x['link']==r['link']) for r in grip)
async def check_registered():
    config=tomllib.loads((Path.home()/'.codex/config.toml').read_text()).get('mcp_servers',{}).get('robot-spheres')
    mode='registered configuration' if config else 'explicit local stdio server; no registered robot-spheres entry'
    if config is None:config=dict(command=sys.executable,args=['-I','-m','robot_spheres_mcp.server'],env={'ROBOT_SPHERES_PROJECT':str(ROOT)})
    env=dict(os.environ);env.update(config.get('env',{}))
    async with stdio_client(StdioServerParameters(command=config['command'],args=config['args'],env=env)) as (r,w):
        async with ClientSession(r,w) as client:
            await client.initialize();tools=await client.list_tools();assert len(tools.tools)==10
            cap=await client.call_tool('capabilities',{});assert not cap.isError and all(cap.structuredContent['availability'].values())
            # Validate durable published snapshots without requiring disposable job history.
            for stem in ('robot','gripper'):
                current=json.loads((robotdir/(stem+'_vamp.json')).read_text())
                build=Path(current['build_dir'])
                assert Path(current['validation']['header']).is_file()
                assert Path(current['build_arguments']['model_dir']).is_dir()
                assert Path(current['build_arguments']['srdf']).is_file()
                for filename in ('collision_check.cpp','compile_command.json','cricket.json','joint_order.json'):
                    assert (build/filename).is_file()
                assert digest(build/'robot.hh')==current['header_sha256']
            return [t.name for t in tools.tools],mode
names,mode=asyncio.run(check_registered());report=dict(published=results,server_mode=mode,tools=names,checks=['SAPIEN final URDF loading and independent FK','Published sphere geometry matches certified snapshot','Gripper is exact subtree subset','Final/source-VAMP header hashes agree','Stdio MCP handshake','Self-contained published snapshots independent of job history'])
(robotdir/'validation/publication_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
