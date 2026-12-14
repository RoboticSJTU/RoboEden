"""Fixed RGB-D replay: lazy Robot environment versus full preparation/rebuild.

Requires the saved pick/place case format and Pillow. Optional failure replay
also uses the installed action tools; neither path executes simulator actions.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, base64, gc, hashlib, io, json, sys, time
import numpy as np
import torch
from PIL import Image
from roboeden_robot import RobotRegistry
from roboeden_pointcloud import voxelize, to_pointcloud

ROOT=Path(__file__).resolve().parents[4]


def timed(fn):
    torch.cuda.synchronize();start=time.perf_counter_ns()
    result=fn();torch.cuda.synchronize()
    return result,(time.perf_counter_ns()-start)/1e6


def initial_observation(case,robot):
    source=next((case/'control').glob('*/views.json')).parent
    views=json.loads((source/'views.json').read_text());images=[];paths=[source/'views.json']
    for name,folder in views.items():
        path=source/folder/'observation.npz';d=np.load(path);paths.append(path)
        images.append(SimpleNamespace(name=name,rgb=d['rgb'],depth=d['depth'],extras={'pixel_center_offset':.5}))
    q=d['joints']
    obs=SimpleNamespace(images=images,robot_state=SimpleNamespace(joint_names=robot.joint_names[:7],
        joint_positions=q[:7],gripper_joint_positions=q[7:]),robot_base_link=robot.spec.root_link,
        robot_base_pose_world=d['T_world_root'])
    return obs,source,paths


def public_observation(path):
    messages=json.loads(path.read_text());meta=json.loads(next(m['text'] for m in messages if m['type']=='text'))
    rgbs=[np.array(Image.open(io.BytesIO(base64.b64decode(m['data'])))) for m in messages if m['type']=='image']
    images=[]
    for camera,rgb in zip(meta['cameras'],rgbs):
        name=camera['camera_id'];depth=np.frombuffer(base64.b64decode(meta['depth_f32_le'][name]),dtype='<f4').reshape(camera['height'],camera['width']).copy()
        images.append(SimpleNamespace(name=name,rgb=rgb,depth=depth,extras={'pixel_center_offset':.5}))
    return SimpleNamespace(images=images,robot_state=SimpleNamespace(joint_names=tuple(meta['joint_names']),
        joint_positions=np.array(meta['joint_positions']),gripper_joint_positions=np.array(meta['gripper_joint_positions'])),
        robot_base_link=meta['robot_base_link'],robot_base_pose_world=np.array(meta['robot_base_pose_world']))


def rebuild(mp,snapshot,attachment=None,body_points=None):
    raw=(to_pointcloud(voxelize(list(snapshot.images.values())),T_target_world=np.linalg.inv(snapshot.T_world_root))
         if body_points is None else body_points)
    points=mp.filter_self_from_pointcloud(raw,snapshot.joints,attachment=attachment)
    radii=mp.native.min_max_radii()
    return SimpleNamespace(pointcloud=points,context=mp.prepare_context(pointcloud=points,
        attachment=attachment,query_radius_range=radii))


def compare(mp,a,b,states):
    np.testing.assert_array_equal(a.pointcloud,b.pointcloud)
    mp.validate(states,context=a.context);mp.validate(states,context=b.context)
    va,qa=timed(lambda:mp.validate(states,context=a.context));vb,qb=timed(lambda:mp.validate(states,context=b.context))
    np.testing.assert_array_equal(va,vb)
    np.testing.assert_array_equal(mp.validate_motions(states[:32],states[32:64],context=a.context),
                                  mp.validate_motions(states[:32],states[32:64],context=b.context))
    return qa,qb,int((~va).sum())


def run(case,output,repeats,robot_id=None):
    if robot_id is None:
        from roboeden_robot import load_selection
        robot_id=load_selection().robot_id
    output.mkdir(parents=True,exist_ok=True);rows=[];inputs=[]
    for i in range(repeats):
        robot=RobotRegistry(ROOT/'runtime/resources/robots').robot(robot_id);mp=robot.motion_planning
        obs,source,paths=initial_observation(case,robot);inputs=paths+[source/'environment.npz',case/'control/place_public_observation.json']
        snapshot=robot.capture_context(obs,observation_id='initial')
        q=snapshot.configuration.configuration;rng=np.random.default_rng(14041)
        pool=rng.uniform(*mp.limits.T,(4096,len(q))).astype('f4');pool[:,7:]=q[7:]
        pool=pool[mp.validate(pool)]
        # Warm GPU projection/reduction without populating Robot's cache.
        warm=rebuild(mp,snapshot);flags=mp.validate(pool,context=warm.context)
        hit,clear=pool[~flags],pool[flags];k=min(64,len(hit))
        broad=np.concatenate((hit[:k],clear,hit[k:]))[:128]
        near=np.repeat(q[None],128,0);near[:,:7]+=rng.uniform(-.3,.3,(128,7));near=np.clip(near,*mp.limits.T).astype('f4')
        states=np.empty((256,len(q)),dtype='f4');states[::2],states[1::2]=near,broad
        env=np.load(source/'environment.npz')
        attachment=dict(spheres=env['spheres'],T_eef_object=np.linalg.inv(snapshot.T_root_eef)@env['T_root_object'])
        updates=[];original=mp.update_voxel_context
        def track(*args,**kwargs):
            result=original(*args,**kwargs);updates.append(result);return result
        mp.update_voxel_context=track
        def pair(name,cache,baseline):
            if i%2:
                b,bms=timed(baseline);a,ams=timed(cache)
            else:
                a,ams=timed(cache);b,bms=timed(baseline)
            qa,qb,hits=compare(mp,a,b,states)
            row=dict(operation=name,repeat=i,cache_ms=ams,rebuild_ms=bms,
                cache_query_256_ms=qa,rebuild_query_256_ms=qb,collisions=hits,metrics=a.metrics)
            if updates:
                u=updates[-1];row['last_update']=dict(difference_ms=u.difference_nanoseconds/1e6,
                    conversion_ms=u.pointcloud_nanoseconds/1e6,mapping_ms=u.mapping_nanoseconds/1e6,
                    native_ms=u.point_update.native_nanoseconds/1e6,total_ms=u.total_nanoseconds/1e6)
            rows.append(row);print(json.dumps(row),flush=True)
            return a
        base=pair('build',lambda:robot.prepare_vamp_environment(),lambda:rebuild(mp,snapshot))
        before=base.pointcloud.copy()
        pair('reuse',lambda:robot.prepare_vamp_environment(),lambda:rebuild(mp,snapshot))
        derived=pair('derive',lambda:base.derive(attachment),lambda:rebuild(mp,snapshot,attachment,body_points=before))
        np.testing.assert_array_equal(base.pointcloud,before)
        saved=derived.pointcloud.copy()
        next_snapshot=robot.capture_context(public_observation(case/'control/place_public_observation.json'),observation_id='next')
        pair('update',lambda:robot.prepare_vamp_environment(context=next_snapshot),lambda:rebuild(mp,next_snapshot))
        np.testing.assert_array_equal(derived.pointcloud,saved)
        robot.clear_vamp_environment();mp.update_voxel_context=original
        del base,derived,warm,robot,mp;gc.collect()
    summary=[]
    for name in ('build','reuse','derive','update'):
        group=[r for r in rows if r['operation']==name]
        summary.append(dict(operation=name,**{key:float(np.median([r[key] for r in group]))
            for key in ('cache_ms','rebuild_ms','cache_query_256_ms','rebuild_query_256_ms')}))
    sources=[Path(__file__),ROOT/'runtime/libraries/robot/src/roboeden_robot/vamp_environment.py',
        ROOT/'runtime/libraries/robot/src/roboeden_robot/motion_planning/voxel_context.py',
        ROOT/'runtime/libraries/robot/src/roboeden_robot/motion_planning/api.py',ROOT/'runtime/resources/robots'/robot_id/'robot_config.json']
    result=dict(repeats=repeats,rows=rows,summary=summary,compared_states=256*len(rows),compared_motions=32*len(rows),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        scope='Fixed saved RGB-D replay, alternating measurement order. Warm GPU; first-frame preparation still builds CAPT. No simulator actions. Baseline payload path reuses already body-filtered points, then fully rebuilds static CAPT. Query is a warmed 256-state CPU collision batch, separate from preparation.')
    (output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


def diagnose(case,output,robot_id=None):
    """Compare fixed failing input and inspect the original fitter at rejection."""
    from roboeden_action_tools.perception import masked_object_points
    robot=RobotRegistry(ROOT/'runtime/resources/robots').robot(robot_id);mp=robot.motion_planning
    snapshot=robot.capture_context(public_observation(case/'control/place_public_observation.json'))
    base=robot.prepare_vamp_environment();plain=rebuild(mp,snapshot)
    np.testing.assert_array_equal(base.pointcloud,plain.pointcloud)
    action=json.loads((case/'result.json').read_text())['place'];folder=case/'control'/action['artifact_id']
    masks=dict(np.load(folder/'place_masks.npz'))
    points=masked_object_points(base.pointcloud,snapshot,masks)
    legacy=masked_object_points(plain.pointcloud,snapshot,masks);np.testing.assert_array_equal(points,legacy)
    if robot_id is None:
        from roboeden_robot import load_selection
        robot_id=load_selection().robot_id
    output.mkdir(parents=True,exist_ok=True);np.save(output/'object_points.npy',points)
    failures=[];details={}
    for name,target in [('cached',points),('full_rebuild',legacy)]:
        captured={}
        def trace(frame,event,arg):
            if frame.f_code.co_name=='_from_points' and event=='exception' and isinstance(arg[1],ValueError):
                if 'inward/self-filter gap bound' in str(arg[1]):captured.update(frame.f_locals)
            return trace
        sys.settrace(trace)
        try:
            result=robot.points_to_attachment(target,context=snapshot)
            failures.append(dict(path=name,failed=False,spheres=len(result['spheres'])))
        except ValueError as error:failures.append(dict(path=name,failed=True,reason=str(error)))
        finally:sys.settrace(None)
        if captured:
            local=captured['local'];centers=captured['sphere_centers'];radii=captured['sphere_radii']
            maxima=[];bad=0
            for block in local.split(max(1,4_000_000//len(centers))):
                gaps=(torch.cdist(block,centers)-radii).amin(1)
                maxima.append(float(gaps.max().item()));bad+=int((gaps+captured['guard']>=captured['gap_limit']).sum())
            details[name]=dict(input_points=len(target),root_aabb_extent_m=np.ptp(target,axis=0).tolist(),
                fitted_extent_m=captured['extent'].tolist(),grid_counts=captured['count'],grid_steps_m=captured['steps'].tolist(),
                candidate_spheres=len(centers),max_spheres=captured['budget'],gap_limit_m=captured['gap_limit'],
                protrusion_limit_m=captured['protrusion'],max_observed_gap_m=max(maxima),violating_points=bad)
    receipt=dict(body_points_bitwise_equal=True,object_points_bitwise_equal=True,failures=failures,details=details,
        object_points_sha256=hashlib.sha256(points.tobytes()).hexdigest(),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [case/'control/place_public_observation.json',folder/'place_masks.npz']},
        scope='Saved failed observation and saved observed target masks only. Fitter unchanged; Python exception tracing collects its existing rejection geometry. Render-label evaluation is not used to form points.')
    (output/'failure_replay.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--robot-id',default=None);p.add_argument('--diagnose',action='store_true');args=p.parse_args()
    if args.repeats<1:p.error('--repeats must be positive')
    diagnose(args.case,args.output,args.robot_id) if args.diagnose else run(args.case,args.output,args.repeats,args.robot_id)
