"""Actual SAPIEN review of arbitrary RGB-D fitted objects and articulations.

All scene resources and estimates are explicit in the assembly. No source capture
code, source CAD or true extrinsics are consulted. Output is evidence, not approval.
"""
import argparse, json, fcntl
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2, numpy as np
from replication_runtime import read_config, save, sha
from render_checks import pose, look_at


def check_shape_estimates(spec):
    for key in ('contact_offset_m','rest_offset_m','friction_estimate','static_friction_estimate','dynamic_friction_estimate','restitution_estimate'):
        if key in spec and not np.isfinite(spec[key]):raise ValueError('Non-finite '+key)
    if 'contact_offset_m' in spec and spec['contact_offset_m']<=max(0,spec.get('rest_offset_m',0)):raise ValueError('Contact offset must exceed rest offset and zero')
    if 'rest_offset_m' in spec and 'contact_offset_m' not in spec:raise ValueError('Rest offset requires explicit contact offset')
    for key in ('friction_estimate','static_friction_estimate','dynamic_friction_estimate'):
        if key in spec and not 0<=spec[key]<=10:raise ValueError('Invalid '+key)
    if 'restitution_estimate' in spec and not 0<=spec['restitution_estimate']<=1:raise ValueError('Invalid restitution estimate')


def apply_shape_estimates(shapes,spec):
    """Apply optional assembly estimates and record actual PhysX readback."""
    import sapien
    check_shape_estimates(spec);result=[]
    for shape in shapes:
        if 'contact_offset_m' in spec:
            shape.set_contact_offset(spec['contact_offset_m']);shape.set_rest_offset(spec.get('rest_offset_m',0))
        if any(k in spec for k in ('friction_estimate','static_friction_estimate','dynamic_friction_estimate','restitution_estimate')):
            old=shape.get_physical_material()
            static=spec.get('static_friction_estimate',spec.get('friction_estimate',old.static_friction))
            dynamic=spec.get('dynamic_friction_estimate',spec.get('friction_estimate',old.dynamic_friction))
            shape.set_physical_material(sapien.physx.PhysxMaterial(static,dynamic,spec.get('restitution_estimate',old.restitution)))
        mat=shape.get_physical_material()
        result.append(dict(contact_offset_m=shape.get_contact_offset(),rest_offset_m=shape.get_rest_offset(),static_friction=mat.static_friction,dynamic_friction=mat.dynamic_friction,restitution=mat.restitution))
    return result


def check_inspection_camera(spec):
    """If a custom overview is supplied, validate its eye and target before rendering."""
    if 'inspection_target_world' not in spec and 'inspection_eye_world' not in spec:
        return  # Reuse a recorded camera, without inventing gravity or a viewpoint.
    vectors = []
    for key in ('inspection_target_world', 'inspection_eye_world'):
        if key not in spec:
            raise ValueError('Missing required inspection camera field: '+key)
        value = np.asarray(spec[key], dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('Expected finite 3-vector: '+key)
        vectors.append(value)
    if np.linalg.norm(vectors[0]-vectors[1]) <= 1e-8:
        raise ValueError('Inspection eye and target must differ')


def check(spec):
    if spec['phase'] not in ('registration','final'):raise ValueError('Unknown validation phase')
    check_inspection_camera(spec)
    objects=spec['objects'];arts=spec.get('articulations',[])
    for item in [*objects,*arts,spec.get('table_physics_estimates',{})]:check_shape_estimates(item)
    names=[o['name'] for o in objects+arts]
    if not names or len(set(names))!=len(names):raise ValueError('Object names must be nonempty and unique')

    files={spec[k] for k in ('video','poses','observations','depth_manifest','image_selection')}
    selection=json.loads(Path(spec['image_selection']).read_text())
    selected=set(selection['objects'])
    if not set(names)<=selected or (spec['phase']=='final' and set(names)!=selected):
        raise ValueError('Assembly/selection mismatch')
    if spec['phase']=='final' and 'inventory_path' in selection:
        inventory_path=Path(spec['image_selection']).parent/selection['inventory_path']
        if sha(inventory_path)!=selection['inventory_sha256']:
            raise ValueError('Inventory hash mismatch')
        inventory=json.loads(inventory_path.read_text())['objects']
        if set(names)!={item['id'] for item in inventory}:
            raise ValueError('Final assembly must cover the reviewed inventory')
        files.add(str(inventory_path))
    for obj in objects:
        files.add(obj['visual_mesh']);files.update(obj.get('collision_meshes',[]))
        if spec['phase']=='final' and not obj.get('collision_meshes'):raise ValueError('Final dynamic objects need explicit reviewed collision meshes')
        T=np.asarray(obj['T_world_model_rigid']);s=np.asarray(obj['xyz_scale'])
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5) or np.linalg.det(T[:3,:3])<.999 or s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<=0):raise ValueError('Invalid transform/scale')
    for art in arts:
        urdf=Path(art['urdf_path']);files.add(str(urdf))
        for tag in ET.parse(urdf).iter():
            if tag.tag in ('mesh','texture') and 'filename' in tag.attrib:
                ref=Path(tag.attrib['filename']);target=(urdf.parent/ref).resolve()
                if ref.is_absolute() or not target.is_relative_to(urdf.parent.resolve()):raise ValueError('URDF resources must be local relative paths')
                files.add(str(target))
    for path in files:
        if not Path(path).is_file():raise FileNotFoundError(path)
        digest=spec.get('frozen_sha256',{}).get(path)
        if digest is not None and digest!=sha(path):raise ValueError('Stale assembly hash: '+path)
    return sorted(files)


def preview_frames(frames, selected=None, limit=2):
    """Render a few useful references, not every observed frame."""
    if selected is not None:
        lookup={f['frame_index']:f for f in frames}
        return [lookup[fid] for fid in dict.fromkeys(selected)]
    if not frames:return []
    if type(limit) is not int or limit<1:raise ValueError('preview_views must be positive')
    return [frames[i] for i in np.unique(np.linspace(0,len(frames)-1,min(limit,len(frames)),dtype=int))]


def run(spec,cfg,out,files=None):
    from roboeden_sapien import Scene,SceneConfig,ObjectConfig,ArticulationConfig,CameraConfig
    from roboeden_sapien.scene import CV_FROM_SAPIEN
    files=check(spec) if files is None else files
    vcfg=cfg['validation']
    obs=json.loads(Path(spec['observations']).read_text())
    poses=json.loads(Path(spec['poses']).read_text());dm=json.loads(Path(spec['depth_manifest']).read_text())
    if poses.get('uses_sfm') or poses.get('uses_vggt') or poses.get('uses_truth_poses'):raise ValueError('Unexpected pose source')
    table=obs.get('table_plane_world')
    if not table and spec['phase']=='final':
        raise ValueError('Final assembly needs observed support. Fuse a support view from this recording; keep valid object fits.')
    if table:
        n=np.asarray(table['normal']);u=np.asarray(table['basis_u_world']);v=np.asarray(table['basis_v_world'])
        if not np.allclose(np.linalg.norm(n),1):raise ValueError('Table normal must be unit length')
        lo,hi=np.asarray(table['observed_uv_bounds_m']);thickness=spec['table_thickness_estimate_m']
        tableT=np.eye(4);tableT[:3,:3]=np.column_stack([u,v,n]);tableT[:3,3]=np.asarray(table['origin_world_m'])+np.column_stack([u,v])@((lo+hi)/2)-n*thickness/2
    report=dict(status='running',quality_accepted=False,phase=spec['phase'],assembly_sha256={path:sha(path) for path in files},review_mode='preview',input_files=files,
        world_frame=poses['world_frame'],tests={},previews=[],limitations=['Unobserved structure and asset parameters are estimates.'])
    hz=vcfg.get('physics_hz',240)
    gravity=tuple(-9.81*n) if table else (0.,0.,0.)
    with Scene(SceneConfig(ground=False,physics_hz=hz,gravity=gravity)) as scene:
        import sapien
        scene.native.set_ambient_light([.6,.6,.6])
        report['applied_shape_parameters']={}
        if table:
            scene.native.add_directional_light((-n+.3*u).tolist(),[1.5]*3,shadow=False)
            table_actor=scene.add_object(ObjectConfig(name='observed_table',body_type='static',T_world_object=tableT.tolist(),half_size=[*((hi-lo)/2),thickness/2],color=(.56,.50,.42)))
            report['applied_shape_parameters']['observed_table']=apply_shape_estimates(table_actor.find_component_by_type(sapien.physx.PhysxRigidBaseComponent).get_collision_shapes(),spec.get('table_physics_estimates',{}))
        else:
            report['limitations'].append('Registration preview only: support and gravity are not established.')
        actors={};arts={};ids={}
        for o in spec['objects']:
            actors[o['name']]=scene.add_object(ObjectConfig(name=o['name'],shape='mesh',body_type='static' if spec['phase']=='registration' else 'dynamic',visual_mesh=o['visual_mesh'],collision_meshes=o.get('collision_meshes',[]),scale=o['xyz_scale'],T_world_object=o['T_world_model_rigid'],density=o.get('density_estimate_kg_m3',500),friction=o.get('friction_estimate',.7),restitution=o.get('restitution_estimate',.05)))
            report['applied_shape_parameters'][o['name']]=apply_shape_estimates(actors[o['name']].find_component_by_type(sapien.physx.PhysxRigidBaseComponent).get_collision_shapes(),o)
            ids[o['name']]=[actors[o['name']].per_scene_id]
        for a in spec.get('articulations',[]):
            art=scene.load_articulation(ArticulationConfig(name=a['name'],urdf_path=a['urdf_path'],T_world_root=a['T_world_root'],fixed_root=a.get('fixed_root',True),initial_joints=a['initial_joints'],stiffness=a['drive_stiffness'],damping=a['drive_damping'],gravity_compensation=a.get('gravity_compensation',False)))
            arts[a['name']]=art;ids[a['name']]=[link.entity.per_scene_id for link in art.get_links()]
            report['applied_shape_parameters'][a['name']]={link.name:apply_shape_estimates(link.get_collision_shapes(),a) for link in art.get_links()}
            for joint in art.get_active_joints():joint.set_friction(a['joint_friction'])
        K=np.array(poses['K_integer_center'],dtype=float);nativeK=K.copy();nativeK[:2,2]+=.5
        if not np.allclose(K,obs['K_integer_center']):raise ValueError('Observation K mismatch')
        cam=scene.add_camera(CameraConfig(name='observation',width=dm['width'],height=dm['height'],K=nativeK.tolist(),T_parent_camera=np.eye(4).tolist()))
        camera_rows={f['frame_index']:f for f in poses['frames']}
        cap=cv2.VideoCapture(spec['video'])
        sam=None
        if cfg.get('quality',{}).get('require_rendered_sam3',False):
            from roboeden_segmentation.runtime import connect_or_start
            from usage_checks import rendered_sam3
            selected=json.loads(Path(spec['image_selection']).read_text())
            inventory=json.loads((Path(spec['image_selection']).parent/selected['inventory_path']).read_text())
            prompts={item['id']:item.get('sam_prompt',item.get('description',item['id'].replace('_',' '))) for item in inventory['objects']}
            sam=connect_or_start(options={'config_path':str(Path(__file__).resolve().parents[6]/'roboeden/stages/scene_replication/reconstruction/libraries/config.toml')})
        frame_ids=spec.get('preview_frame_ids')
        # Explicit comparisons need a recorded camera, not another segmentation.
        reference_frames=poses['frames'] if frame_ids is not None else obs['frames']
        views=preview_frames(reference_frames,frame_ids,vcfg.get('preview_views',2))
        for f in views:
            fid=f['frame_index'];record=camera_rows[fid]
            if not record['reliable']:raise ValueError('Cannot render unlocalized frame')
            cam.entity.set_pose(pose(np.array(record['T_world_camera'])@CV_FROM_SAPIEN))
            render=scene.capture_observation(['observation'],include_segmentation=sam is not None)['observation']
            if sam is not None:
                report.setdefault('rendered_sam3',[]).append(rendered_sam3(render.rgb,render.segmentation,ids,prompts,sam,out,fid,cfg['quality'].get('sam_confidence_threshold',.2)))
            cap.set(cv2.CAP_PROP_POS_FRAMES,fid);ok,bgr=cap.read()
            if not ok:raise ValueError('RGB decode failed')
            image=out/f'comparison_{fid:06d}.jpg'
            cv2.imwrite(str(image),np.concatenate([bgr,cv2.cvtColor(render.rgb,cv2.COLOR_RGB2BGR)],axis=1))
            report['previews'].append(dict(frame_id=fid,path=str(image),kind='reference_left_render_right'))
        cap.release()
        if sam is not None:sam.close_client()
        # A custom overview is optional; a measured reference camera is also valid.
        reference=camera_rows[views[0]['frame_index']] if views else poses['frames'][0]
        measured=np.asarray(reference['T_world_camera'])
        if 'inspection_eye_world' in spec:
            up=n if table else -np.asarray(reference['T_world_camera'])[:3,1]  # image up, not gravity
            view=look_at(np.asarray(spec['inspection_eye_world'],dtype=float),
                         np.asarray(spec['inspection_target_world'],dtype=float),up)
            inspection_config=CameraConfig(name='inspection',width=960,height=720,fovy=.85,T_parent_camera=view.tolist())
        else:
            inspection_config=CameraConfig(name='inspection',width=dm['width'],height=dm['height'],K=nativeK.tolist(),T_parent_camera=measured.tolist())
        scene.add_camera(inspection_config)
        rgb=scene.capture_observation(['inspection'])['inspection'].rgb
        cv2.imwrite(str(out/'scene.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        # Preserve delivery settings and initial placement before changing preview arrangements.
        save(out/'scene_definition.json',scene.get_scene_definition().model_dump(mode='json'))
        report['tests']['load']={'completed':True,'rigids':list(actors),'articulations':list(arts),
            'joint_names':{name:[joint.name for joint in art.get_active_joints()] for name,art in arts.items()}}
        for name,art in arts.items():
            initial=art.get_qpos().copy()
            try:
                opened=initial.copy()
                for index,(low,high) in enumerate(art.get_qlimits()):
                    if np.isfinite([low,high]).all():
                        opened[index]=high if abs(high-initial[index])>=abs(low-initial[index]) else low
                art.set_qpos(opened)
                image=out/f'articulation_{len(report["previews"]):03d}_open.jpg'
                rgb=scene.capture_observation(['inspection'])['inspection'].rgb
                cv2.imwrite(str(image),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                report['previews'].append(dict(object_id=name,path=str(image),kind='joint_position_preview',qpos=opened.tolist()))
            finally:
                art.set_qpos(initial)
        report['status']='completed_requires_main_visual_review';report['final_state']=scene.get_scene_state()
    save(out/'validation.json',report)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Scene preview</title><style>body{font:16px system-ui;max-width:1100px;margin:24px auto}img{max-width:100%}</style><h1>Exported scene previews</h1><img src="scene.jpg"><p><a href="validation.json">Preview record</a></p>'+''.join(f'<figure><img loading="lazy" src="{Path(row["path"]).name}"><figcaption>{row["kind"]}</figcaption></figure>' for row in report['previews']))


def main():
    p=argparse.ArgumentParser();p.add_argument('--assembly',required=True);p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--check-inputs',action='store_true');a=p.parse_args()
    spec=json.loads(Path(a.assembly).read_text());files=check(spec);cfg=read_config(a.config)
    if a.check_inputs:print('Inputs and hashes valid');return
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    from scene_assets_mcp import jobs
    lock=jobs.home()/'worker.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX);run(spec,cfg,out,files)

if __name__=='__main__':main()
