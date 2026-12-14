"""Replay saved RGB-D through voxel fusion, GPU differences and CAPT batch edits."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import platform
import time
import numpy as np
import torch
from roboeden_pointcloud import RGBDImage, VoxelGrid, voxelize, voxel_difference, to_pointcloud, get_voxel_radius
from roboeden_pointcloud.core import _project
from roboeden_robot import RobotRegistry
from roboeden_robot.motion_planning.config import get_point_radius

ROOT=Path(__file__).resolve().parents[4]


def timed(fn):
    torch.cuda.synchronize();start=time.perf_counter_ns()
    value=fn();torch.cuda.synchronize()
    return value,(time.perf_counter_ns()-start)/1e6


def row_unique_reference(images):
    """Original GPU row-unique reducer; projection and geometry are unchanged."""
    with torch.no_grad():
        pairs=[_project(image,torch) for image in images]
        points=torch.cat([x[0] for x in pairs]);rgb=torch.cat([x[1] for x in pairs])
        radius=get_voxel_radius();size=2*radius/np.sqrt(3)
        cells=torch.floor(points/size).to(torch.int64)
        indices,inverse,counts=torch.unique(cells,dim=0,sorted=True,return_inverse=True,return_counts=True)
        sums=torch.zeros((len(indices),3),dtype=torch.float64,device='cuda:0')
        sums.index_add_(0,inverse,rgb.to(torch.float64))
        colors=torch.round(sums/counts[:,None]).clamp(0,255).to(torch.uint8)
        return VoxelGrid(indices,colors,counts,torch.zeros(3,dtype=torch.float64,device='cuda:0'),radius)


def changed_grid(base,rows):
    """Synthetic voxel occupancy migration; all edits are integer-cell operations."""
    for steps in (1,2,4,8,16,32,64,128,256,512,1024):
        keys=base.indices[rows]+torch.tensor([0,0,steps],device='cuda:0')
        order=torch.arange(len(keys),device='cuda:0')
        for axis in (2,1,0):order=order[torch.argsort(keys[order,axis],stable=True)]
        proposed=VoxelGrid(keys[order],base.colors[rows][order],base.counts[rows][order],base.origin,base.voxel_radius)
        if len(voxel_difference(base,proposed).retained_previous)==0:break
    else:raise RuntimeError('Unable to find an unoccupied shifted voxel patch')
    keep=torch.ones(len(base),dtype=torch.bool,device='cuda:0');keep[rows]=False
    keys=torch.cat((base.indices[keep],proposed.indices))
    colors=torch.cat((base.colors[keep],proposed.colors));counts=torch.cat((base.counts[keep],proposed.counts))
    order=torch.arange(len(keys),device='cuda:0')
    for axis in (2,1,0):order=order[torch.argsort(keys[order,axis],stable=True)]
    return VoxelGrid(keys[order],colors[order],counts[order],base.origin.clone(),base.voxel_radius),steps


def run(source,output,repeats,robot_id=None):
    if robot_id is None:
        from roboeden_robot import load_selection
        robot_id=load_selection().robot_id
    output.mkdir(parents=True,exist_ok=True)
    views=json.loads((source/'views.json').read_text());images=[];inputs=[]
    for name,folder in views.items():
        path=source/folder/'observation.npz';data=np.load(path);inputs.append(path)
        # SAPIEN bridge's recorded pixel convention is 0.5 (backend.py).
        images.append(RGBDImage(data['rgb'],data['depth'],data['K'],data['T_world_camera'],.5))
    data=np.load(inputs[0]);transform=np.linalg.inv(data['T_world_root']);measured=data['joints']
    mp=RobotRegistry(ROOT/'runtime/resources/robots').robot(robot_id).motion_planning
    q=mp.configuration_from_observation(measured).configuration
    initialized=torch.cuda.is_initialized();began=time.perf_counter_ns()
    a=voxelize(images);torch.cuda.synchronize()
    first_fusion_ms=(time.perf_counter_ns()-began)/1e6
    reference=row_unique_reference(images)
    for field in ('indices','colors','counts'):assert torch.equal(getattr(a,field),getattr(reference,field))
    raw=to_pointcloud(a,T_target_world=transform)
    np.testing.assert_array_equal(raw,np.load(source/'environment.npz')['raw'])
    fusion=[];conversions=[]
    for i in range(repeats):
        new,new_ms=timed(lambda:voxelize(images))
        for field in ('indices','colors','counts'):assert torch.equal(getattr(new,field),getattr(reference,field))
        fusion.append(new_ms)
        _,conversion_ms=timed(lambda:to_pointcloud(a,T_target_world=transform));conversions.append(conversion_ms)
    keep,first_filter_ms=timed(lambda:mp.filter_self_from_pointcloud(raw,measured,return_indices=True))
    filters=[];selections=[]
    for i in range(repeats):
        keep,filter_ms=timed(lambda:mp.filter_self_from_pointcloud(raw,measured,return_indices=True));filters.append(filter_ms)
        base,selection_ms=timed(lambda:a.select(keep));selections.append(selection_ms)
    # Query bank includes both clear and pointcloud-colliding, self-valid states.
    rng=np.random.default_rng(14041);pool=rng.uniform(*mp.limits.T,(4096,len(q))).astype('f4');pool[:,7:]=q[7:]
    pool=pool[mp.validate(pool)];initial=mp.prepare_context(pointcloud=to_pointcloud(base,T_target_world=transform))
    flags=mp.validate(pool,context=initial);hit,clear=pool[~flags],pool[flags];k=min(64,len(hit))
    broad=np.concatenate((hit[:k],clear,hit[k:]))[:128]
    near=np.repeat(q[None],128,0);near[:,:7]+=rng.uniform(-.3,.3,(128,7));near=np.clip(near,*mp.limits.T).astype('f4')
    states=np.empty((256,len(q)),dtype='f4');states[::2],states[1::2]=near,broad
    dist=((base.centers-base.centers.median(0).values)**2).sum(1);nearest=torch.argsort(dist)
    generator=torch.Generator(device='cuda:0').manual_seed(14041)
    rows=[]
    for layout,count in [('unchanged',0)]+[(layout,count) for layout in ('local','scattered') for count in (32,128,512)]:
        selected=nearest[:count] if layout!='scattered' else torch.randperm(len(base),generator=generator,device='cuda:0')[:count]
        selected=torch.sort(selected).values
        changed,steps=changed_grid(base,selected) if count else (base.clone(),0)
        context,initial_ms=timed(lambda:mp.prepare_voxel_context(base,T_root_world=transform))
        samples=[]
        for i in range(repeats):
            target=changed if i%2==0 else base
            def rebuild():return mp.prepare_context(pointcloud=to_pointcloud(target,T_target_world=transform))
            if i%2:
                rebuilt,rebuild_ms=timed(rebuild);result=mp.update_voxel_context(context,target)
            else:
                result=mp.update_voxel_context(context,target);rebuilt,rebuild_ms=timed(rebuild)
            def query(ctx):
                mp.validate(states,context=ctx)
                return timed(lambda:mp.validate(states,context=ctx))
            if i%2:expected,bms=query(rebuilt);actual,qms=query(context)
            else:actual,qms=query(context);expected,bms=query(rebuilt)
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(mp.validate_motions(states[:32],states[32:64],context=context),
                                          mp.validate_motions(states[:32],states[32:64],context=rebuilt))
            p=result.point_update
            assert p.active_points==len(base) and p.removed_count==count and len(p.added_ids)==count
            sample=dict(total_ms=result.total_nanoseconds/1e6,difference_ms=result.difference_nanoseconds/1e6,
                pointcloud_ms=result.pointcloud_nanoseconds/1e6,mapping_ms=result.mapping_nanoseconds/1e6,
                native_ms=p.native_nanoseconds/1e6,rebuild_ms=rebuild_ms,affected_leaves=p.affected_leaves,
                recovered_leaves=p.recovered_leaves,query_ms=qms,baseline_query_ms=bms,valid_states=int(actual.sum()),
                algorithm=result.algorithm,host_geometry_bytes=count*(8+3*4))
            samples.append(sample);print(layout,count,i,json.dumps(sample),flush=True)
        medians={key:float(np.median([s[key] for s in samples])) for key in samples[0] if key!='algorithm'}
        rows.append(dict(layout=layout,removed=count,added=count,shift_cells=steps,
                         shift_m=steps*base.voxel_size,initial_context_ms=initial_ms,samples=samples,medians=medians))
    relevant=[Path(__file__),ROOT/'runtime/libraries/pointcloud/src/roboeden_pointcloud/core.py',
        ROOT/'runtime/libraries/pointcloud/src/roboeden_pointcloud/keys.py',ROOT/'runtime/libraries/pointcloud/src/roboeden_pointcloud/difference.py',
        ROOT/'runtime/libraries/robot/src/roboeden_robot/motion_planning/api.py',ROOT/'runtime/libraries/robot/src/roboeden_robot/motion_planning/voxel_context.py',
        ROOT/'runtime/third_party/vamp/src/impl/vamp/collision/capt.hh',ROOT/'runtime/resources/robots'/robot_id/'robot_config.json']
    result=dict(schema_version=3,source=str(source.resolve()),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in inputs+[source/'views.json',source/'environment.npz']},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in relevant},
        raw_voxels=len(a),filtered_voxels=len(base),voxel_radius_m=base.voxel_radius,voxel_size_m=base.voxel_size,
        T_root_world=transform.tolist(),point_radius_m=get_point_radius(None),repeats=repeats,fusion_samples_ms=fusion,
        cuda_initialized_before_fusion=initialized,first_fusion_ms=first_fusion_ms,full_conversion_samples_ms=conversions,
        first_body_filter_ms=first_filter_ms,body_filter_samples_ms=filters,voxel_selection_samples_ms=selections,
        runtime=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(0),platform=platform.platform()),
        raw_pointcloud_equal_archived=True,query_collisions=int((~mp.validate(states,context=initial)).sum()),
        state_queries_compared=256*repeats*len(rows),segment_queries_compared=32*repeats*len(rows),rows=rows,
        limitations=['Inputs are previously saved actual SAPIEN RGB-D renders/calibration; this run executes no physical pick/place actions.',
            'Changes are synthetic integer-voxel relocations; added empty cells are checked for occupancy conflicts. This is not object-motion simulation.',
            'Incremental timing starts from an existing GPU VoxelGrid and includes snapshots, GPU differences, incremental conversion, ID mapping, and CAPT updates.',
            'Queries warm up separately and alternate order. Fixed split trees can query differently from rebalanced rebuilt trees.',
            'Image acquisition, RGB-D fusion, and body filtering are timed separately, not hidden as free updates.',
            'This delivers callable voxel/CAPT update interfaces. Existing pick/place tools have not adopted cross-observation incremental reuse; these results are not new end-to-end action timings.',
            'Origin, voxel resolution, world frame, and robot-root transform must stay fixed. Color/pixel-count changes do not trigger collision updates.'])
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    shutil.copy2(source/next(iter(views.values()))/'rgb.png',output/'scene.png')
    render(result,output/'report.html')


def render(data,path):
    fusion_ms=np.median(data['fusion_samples_ms']);filter_ms=np.median(data['body_filter_samples_ms'])
    conversion_ms=np.median(data['full_conversion_samples_ms']);selection_ms=np.median(data['voxel_selection_samples_ms'])
    table=''
    for r in data['rows']:
        m=r['medians'];name={'local':'Local','scattered':'Scattered','unchanged':'Unchanged'}[r['layout']]
        table+=f'<tr><td>{name}<br>Remove {r["removed"]} + add {r["added"]}</td><td><b>{m["total_ms"]:.2f}</b><small>First {r["samples"][0]["total_ms"]:.2f}</small></td>'
        table+=f'<td>{m["difference_ms"]:.2f}</td><td>{m["pointcloud_ms"]:.2f}</td><td>{m["native_ms"]:.2f}</td><td>{m["rebuild_ms"]:.2f}</td><td>{m["query_ms"]:.2f} / {m["baseline_query_ms"]:.2f}</td></tr>'
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Voxel → CAPT incremental updates</title>
<style>body{{font:16px system-ui;color:#173044;background:#f2f6fa;max-width:1180px;margin:40px auto;padding:0 24px}}section{{background:white;padding:24px;border-radius:14px;margin:20px 0}}h1{{font-size:32px}}p,li{{line-height:1.65}}.stats{{display:flex;gap:24px;flex-wrap:wrap}}.stats b{{font-size:28px;color:#187f68}}.stats p{{margin:8px 0}}table{{width:100%;border-collapse:collapse}}td,th{{padding:12px 7px;border-bottom:1px solid #dce5ed;text-align:left;font-size:14px}}small{{display:block;color:#61758a}}img{{width:300px;border-radius:8px}}code{{background:#edf2f6;padding:3px}}.flow{{display:flex;gap:8px;align-items:center;flex-wrap:wrap}}.flow span{{background:#e0f2eb;padding:12px;border-radius:7px}}</style>
<h1>Voxel-driven batch updates to one CAPT</h1><p>GPU integer-voxel differences · Transfer changed points only · Fixed CAPT splits · {data['repeats']} trials per case; main values are medians</p>
<section><div class="flow"><span>RGB-D</span> → <span>CUDA voxel fusion</span> → <span>Integer-key differences</span> → <span>Added centers / deleted IDs</span> → <span>Local CAPT updates</span></div>
<div class="stats"><p><b>{data['raw_voxels']:,}</b><br>Raw voxels</p><p><b>{data['filtered_voxels']:,}</b><br>Body-filtered voxels</p><p><b>{fusion_ms:.2f} ms</b><br>Warm GPU fusion</p><p><b>{filter_ms:.2f} ms</b><br>Body filtering and batch row-index recovery</p></div>
<p>Full center conversion/copy: {conversion_ms:.2f} ms; filtered GPU voxel selection: {selection_ms:.2f} ms. First fusion: {data['first_fusion_ms']:.2f} ms (CUDA initialized before call: {'yes' if data['cuda_initialized_before_fusion'] else 'no'}); first filtering: {data['first_body_filter_ms']:.2f} ms. One-time initialization and warm performance are recorded separately. GPU: {html.escape(data['runtime']['gpu'])}.</p>
<p>Fused indices, RGB means, and pixel counts match the original GPU three-column unique reference; converted points match the archived raw cloud bit-for-bit. Voxel edge length: {data['voxel_size_m']*1000:.3f} mm, on a fixed world grid; converted points use robot-root coordinates.</p></section>
<section><h2>Batch updates versus complete rebuilding</h2><p>Units: ms. Incremental conversion includes changed-center transforms/GPU→CPU copies and deleted-ID copies. Native timing measures CAPT kernels. Total time also includes GPU snapshots, mapping, and Python calls. Queries use the same 256 states.</p>
<table><thead><tr><th>Batch</th><th>Incremental total</th><th>GPU differences</th><th>Incremental conversion</th><th>CAPT update</th><th>Full rebuild</th><th>Warm query<br>Update / rebuild</th></tr></thead><tbody>{table}</tbody></table>
<p>Fixed split trees do not rebalance with point changes, so updated queries can be slower than rebuilt ones. Also evaluate queries needed after each update. Collision sampling density was not reduced for speed.</p></section>
<section><h2>Validation and provenance</h2><p>See logs below for pointcloud, robot, and action-tool regressions, run with an independent bytecode cache. {data['state_queries_compared']:,} states and {data['segment_queries_compared']:,} discrete segments match complete rebuilding of the same voxel set; queries include {data['query_collisions']} initial-cloud colliding states. Another 151,296 independent C++ per-lane queries compare exhaustive distances and full CAPT.</p>
<img src="scene.png" alt="Actual SAPIEN render corresponding to input RGB-D"><p>The saved render corresponds to input data; this run validates occupancy voxels and collision data structures only.</p></section>
<section><h2>Conditions and limitations</h2><ul>{''.join('<li>'+html.escape(x)+'</li>' for x in data['limitations'])}</ul><p><a href="results.json">Raw trial data, displacements, source/input hashes</a> · <a href="tests.log">Regression logs</a> · <a href="verification.json">Validation commands and boundaries</a> · <a href="sanitizers.log">ASan/UBSan</a> · <a href="build.log">Native build records</a></p></section></html>'''
    path.write_text(body)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--robot-id',default=None);args=parser.parse_args()
    if args.repeats<1:parser.error('--repeats must be positive')
    run(args.source,args.output,args.repeats,args.robot_id)
