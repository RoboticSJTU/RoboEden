"""Validate the robot_configs layout, source alignment and published native kernels."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from robot_spheres_mcp.model import Model,digest
from robot_spheres_mcp.pipeline import load_bundle
from robot_spheres_mcp.paths import local_record, read_publication
from robot_spheres_mcp.build import exclusion_pairs
from robot_spheres_mcp.containment import require_accepted_bundle
from robot_spheres_mcp.self_filter import refresh_profile
from robot_spheres_mcp.gripper_config import validate_descriptor
ROOT=Path(__file__).resolve().parents[1]

def require(condition,message):
    if not condition:raise ValueError(message)

def read(path):return json.loads(path.read_text())

def pose(value):
    a=np.asarray(value,dtype=float)
    require(a.shape==(4,4) and np.isfinite(a).all(),'Invalid pose shape/values')
    require(np.allclose(a[3],[0,0,0,1]) and np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-6) and abs(np.linalg.det(a[:3,:3])-1)<1e-6,'Invalid rigid transform')

def native_check(model,records,meta,folder,runtime):
    names=meta['joint_order']['kernel_joint_order'];joints={j['name']:j for j in model.active}
    q=np.random.default_rng(92716).uniform([joints[n]['lower'] for n in names],[joints[n]['upper'] for n in names],(32,len(names))).astype(np.float32)
    rows=[]
    for row in q:
        joints=dict(zip(names,row));state=runtime.configuration(joints)
        balls=[[s.x,s.y,s.z,s.r] for s in runtime.native.fk(state)]
        flags=[runtime.validate(joints),
               runtime.validate(joints,spheres=[[.4,.1,.5,.02]]),
               runtime.validate(joints,spheres=[[0,0,0,100.]])]
        rows.append([*flags,*np.asarray(balls).ravel(),*np.asarray(runtime.native.eefk(state)).ravel()])
    actual=np.asarray(rows);count=sum(len(r['spheres']) for r in records)
    require(actual.shape==(len(q),3+4*count+16),'Native output shape mismatch')
    pairs=exclusion_pairs(model,str(folder/'robot.srdf'),'rigid_only')
    labels=[r['link'] for r in records for _ in r['spheres']]
    allowed=np.array([[i<j and a!=b and frozenset((a,b)) not in pairs for j,b in enumerate(labels)] for i,a in enumerate(labels)])
    fk_error=eef_error=0.;disagreements=0
    for i,row in enumerate(q):
        transforms=model.fk(dict(zip(names,row)));balls=[]
        for r in records:
            s=np.array(r['spheres']);t=transforms[r['link']];balls.extend(np.c_[s[:,:3]@t[:3,:3].T+t[:3,3],s[:,3]])
        balls=np.array(balls);got=actual[i,3:-16].reshape(-1,4)
        distance=np.linalg.norm(balls[:,None]-got[None],axis=2);ri,ci=linear_sum_assignment(distance)
        fk_error=max(fk_error,float(distance[ri,ci].max()))
        eef_error=max(eef_error,float(np.abs(actual[i,-16:].reshape(4,4)-transforms[meta['build_arguments']['end_effector']]).max()))
        self_hit=np.any((np.linalg.norm(balls[:,None,:3]-balls[None,:,:3],axis=2)<=balls[:,None,3]+balls[None,:,3])&allowed)
        obstacle=np.any(np.linalg.norm(balls[:,:3]-[.4,.1,.5],axis=1)<=balls[:,3]+.02)
        disagreements+=int(not np.array_equal(actual[i,:3],[not self_hit,not(self_hit or obstacle),False]))
    require(fk_error<2e-5 and eef_error<2e-5 and disagreements==0,'Native FK/collision validation failed')
    return dict(states=len(q),max_sphere_fk_error_m=fk_error,max_eef_transform_error=eef_error,collision_disagreements=disagreements)

def validate(folder,native=False):
    folder=Path(folder).resolve();profile=read(folder/'robot_config.json')
    require(folder.parent==ROOT,'Robot folder must be a direct runtime/resources/robots child')
    require(profile['schema_version']==1 and profile['robot_id']==folder.name,'Profile schema/id mismatch')
    filter_config=refresh_profile(folder,check=True)
    for name in ['README.md',profile['assets'],profile['provenance'],'gripper_attachment.json','gripper_seed_spheres.json']:
        require((folder/name).exists(),'Missing '+name)
    model=Model(folder/profile['source_urdf']);active=[j['name'] for j in model.active]
    require(model.root==profile['root_link'] and profile['end_effector'] in model.links,'Invalid root/EEF')
    require(len(set(profile['simulator_joint_order']))==len(active) and set(profile['simulator_joint_order'])==set(active),'Simulator order must include every movable joint exactly once')
    arm=profile['controllable_joint_order'];require(len(set(arm))==len(arm) and set(arm)<=set(active),'Invalid controllable order')
    camera=read(folder/profile['cameras']);require(camera['controllable_joint_order']==arm,'Camera/command joint order mismatch')
    require(camera['base_link']==model.root,'Camera base mismatch');pose(camera['initial_robot_base_pose_world'])
    names=[]
    for c in camera['cameras']:
        names.append(c['name']);require(c['parent_link']=='world' or c['parent_link'] in model.links,'Unknown camera parent')
        require(c['extrinsics']['reference_frame']==c['parent_link'],'Camera extrinsic frame mismatch');pose(c['extrinsics']['T_parent_camera'])
        k=np.array(c['intrinsics']['K']);require(k.shape==(3,3) and np.isfinite(k).all() and k[0,0]>0 and k[1,1]>0,'Invalid camera intrinsics')
    require(len(set(names))==len(names),'Duplicate cameras')
    descriptor=read(folder/profile['graspgenx_config']);validate_descriptor(descriptor,profile)
    attachment=local_record(read(folder/'gripper_attachment.json'),folder)
    require(attachment['root_link']==profile['gripper_root_link'] and Path(attachment['full_robot_urdf'])==model.path,'Gripper attachment/source mismatch')
    report=dict(schema_version=1,robot_id=folder.name,graspgenx_config=profile['graspgenx_config'],cameras=names,models={})
    if native:
        from roboeden_robot import RobotRegistry
        registry=RobotRegistry(folder.parent,robot_id=folder.name)
    for stem in ('robot','gripper'):
        for suffix in ('_spheres.urdf','_spheres.json','_vamp.hh','_vamp.json','_rebuild.sh','_vamp_build'):
            require((folder/(stem+suffix)).exists(),'Missing '+stem+suffix)
        meta=read_publication(folder/(stem+'_vamp.json'));build=folder/(stem+'_vamp_build')
        original,records,manifest=load_bundle(build/'model')
        require(original.path==(folder/profile['models'][stem]['source_urdf']).resolve(),'Published source mismatch')
        require(exclusion_pairs(original,str(folder/(stem+'.srdf')))==exclusion_pairs(original,str(build/'robot.srdf')),'Canonical SRDF policy differs from validated SRDF')
        for key,suffix,hashkey in [('header','_vamp.hh','header_sha256'),('sphere_urdf','_spheres.urdf','sphere_urdf_sha256'),('spheres_json','_spheres.json','spheres_sha256')]:
            path=folder/(stem+suffix);require(Path(meta[key])==path and digest(path)==meta[hashkey],'Stale or misplaced '+key)
        if meta.get('vamp_header') and Path(meta['vamp_header']).exists():require(digest(meta['vamp_header'])==meta['header_sha256'],'VAMP synchronized header mismatch')
        require(original.root==profile['root_link' if stem=='robot' else 'gripper_root_link'],'Published model root mismatch')
        order=meta['joint_order']
        require(set(order['kernel_joint_order'])=={j['name'] for j in original.active if not j.get('mimic')},'Kernel joint set mismatch')
        if stem=='robot':require(order['simulator_joint_order']==profile['simulator_joint_order'],'Published simulator joint order mismatch')
        require(meta['spheres_sha256']==manifest['spheres_sha256'],'Published spheres differ from certified bundle')
        sphere=Model(folder/(stem+'_spheres.urdf'))
        def joints(m):return [(j['name'],j['type'],j['parent'],j['child'],j.get('lower'),j.get('upper'),j['transform'].tolist(),j.get('axis',np.array([])).tolist()) for j in m.joints]
        require(joints(original)==joints(sphere),'Sphere URDF changed source joints')
        require(all(g.tag=='sphere' for geom in sphere.xml.findall('.//collision/geometry') for g in geom),'Non-sphere collision geometry')
        quality=read(build/'model/quality.json')['summary'];certificate=read(build/'model/certificate.json')
        require_accepted_bundle(original,records,manifest,build/'model')
        require(meta['validation']['collision_disagreements']==0,'Recorded native disagreements')
        report['models'][stem]={'spheres':sum(len(r['spheres']) for r in records),'quality':quality}
        if native:report['models'][stem]['native']=native_check(original,records,meta,build,registry.robot(folder.name,stem).motion_planning)
    if native:
        require('python_bindings' in profile,'Missing published Python bindings')
        for spec in registry.models.values():
            runtime=registry.robot(folder.name,spec.kind).motion_planning
            q=runtime.configuration(runtime.limits.mean(axis=1))
            require(len(runtime.native.fk(q))==runtime.native.n_spheres(),'Invalid native sphere FK')
            require(np.asarray(runtime.native.eefk(q)).shape==(4,4),'Invalid native EEF FK')
            require(isinstance(runtime.validate(q),bool),'Invalid Python collision interface')
        report['python_bindings']={'module_name':registry.build_info['module_name'],'verified':True}
    report['passed']=True
    report['pointcloud_self_filter']=filter_config
    return report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);parser.add_argument('--native',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();report=validate(args.folder,args.native);text=json.dumps(report,indent=2)
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(text+'\n')
    print(text)
if __name__=='__main__':main()
