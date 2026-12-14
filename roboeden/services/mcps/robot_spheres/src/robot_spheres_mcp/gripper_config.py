"""Derive full inner-finger boxes from the original URDF collision geometry."""
import hashlib
import json
from pathlib import Path
import numpy as np
from robot_spheres_mcp.model import Model
from .paths import local_record,local_path

from .config import PROJECT
ROOT=PROJECT

def validate_descriptor(d,profile):
    """Reject incompatible sweep frames, malformed volumes and stale source geometry."""
    import xml.etree.ElementTree as ET
    if d['schema_version']!=1 or d['robot_id']!=profile['robot_id']:
        raise ValueError('Gripper descriptor schema/robot mismatch')
    c=d['conventions']
    if (c['length'],c['pose'],c['approach_axis'],c['closing_axis'],c['extents']) != (
        'meter','T_world_gripper_root','+Z','X','full box side lengths, not half-extents'):
        raise ValueError('GraspGenX requires metres, +Z approach and X closing in the gripper root frame')
    if d['root_link']!=profile['gripper_root_link']:
        raise ValueError('Gripper root mismatch')
    d=local_record(d,PROJECT/'runtime/resources/robots'/profile['robot_id'])
    base=PROJECT/'runtime/resources/robots'/profile['robot_id']
    source=local_path(d['source_urdf'],base)
    source_hashes={str(local_path(path,base)):value for path,value in d['source_sha256'].items()}
    expected=PROJECT/'runtime/resources/robots'/profile['robot_id']/profile['models']['gripper']['source_urdf']
    if source.resolve()!=expected.resolve() or str(source) not in source_hashes:
        raise ValueError('Gripper source must match the robot profile and be hashed')
    for path,digest in source_hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Gripper configuration is stale; regenerate from original collision geometry')
    sphere_path=PROJECT/'runtime/resources/robots'/profile['robot_id']/'gripper_spheres.urdf'
    joints={j.get('name'):j for j in ET.parse(sphere_path).getroot().findall('joint') if j.get('type')!='fixed'}
    for state in ('open','close'):
        if set(d[state])!=set(joints):raise ValueError('Gripper joint names do not match source URDF')
        for name,value in d[state].items():
            limit=joints[name].find('limit')
            if not np.isfinite(value) or not float(limit.get('lower'))<=value<=float(limit.get('upper')):
                raise ValueError('Gripper state exceeds URDF limits')
    for name in ('extents_open','offset_open','extents_mid','offset_mid'):
        v=np.asarray(d['sweep'][name],dtype=float)
        if v.shape!=(3,) or not np.isfinite(v).all() or (name.startswith('extents') and (v<=0).any()):
            raise ValueError('Invalid GraspGenX sweep '+name)
    if d['sweep']['gripper_type']!=0 or not np.isfinite(d['sweep']['fingertip_depth']) or d['sweep']['fingertip_depth']<=0:
        raise ValueError('Only parallel-jaw GraspGenX descriptors with positive fingertip depth are supported')

def derive(robot_id=None):
    from roboeden_robot import load_selection
    directory=load_selection().robot_dir if robot_id is None else ROOT/'runtime/resources/robots'/robot_id
    if robot_id is None:robot_id=directory.name
    profile=json.loads((directory/'robot_config.json').read_text())
    SOURCE=directory/profile['models']['gripper']['source_urdf']
    model=Model(SOURCE)
    opened={j['name']:j['upper'] if j['lower']==0 else j['lower'] for j in model.active}
    closed={j['name']:0. for j in model.active}
    groups=[]
    for joint in model.active:
        group={joint['child']}
        for j in model.ordered:
            if j['parent'] in group: group.add(j['child'])
        groups.append(group)
    if len(groups)!=2: raise ValueError('Expected two independent finger subtrees')
    def envelope(q):
        transforms=model.fk(q);boxes=[]
        for group in groups:
            points=np.concatenate([g['mesh'].vertices@transforms[g['link']][:3,:3].T+transforms[g['link']][:3,3]
                                   for g in model.geometries if g['link'] in group])
            boxes.append((points.min(0),points.max(0)))
        boxes.sort(key=lambda b:(b[0][0]+b[1][0])/2)
        lo=np.min([b[0] for b in boxes],axis=0);hi=np.max([b[1] for b in boxes],axis=0)
        lo[0]=boxes[0][1][0];hi[0]=boxes[1][0][0]
        if np.any(hi<=lo): raise ValueError('No positive inner-finger envelope')
        return (hi-lo).tolist(),((hi+lo)/2).tolist()
    ext,off=envelope(opened)
    ext_mid,off_mid=envelope({k:(v+closed[k])/2 for k,v in opened.items()})
    sweep=dict(extents_open=ext,offset_open=off,extents_mid=ext_mid,offset_mid=off_mid,
               gripper_type=0,fingertip_depth=off[2]+ext[2]/2)
    assets={str(SOURCE),*model.assets.keys()}
    return dict(schema_version=1,robot_id=robot_id,
                conventions=dict(length='meter',pose='T_world_gripper_root',approach_axis='+Z',closing_axis='X',
                                 extents='full box side lengths, not half-extents',geometry_source='original URDF collision geometry, not spheres'),
                source_urdf=str(SOURCE),root_link=model.root,open=opened,close=closed,
                finger_subtrees=[sorted(g) for g in groups],sweep=sweep,
                method='Original collision geometry; gap between finger subtrees along X, union bounds along Y/Z; includes fixed fingertip pads. Same envelope rule as upstream wizard estimate_inner_sweep_volume.',
                source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(assets)})

def load(robot_id=None):
    from roboeden_robot import load_selection
    directory=load_selection().robot_dir if robot_id is None else ROOT/'runtime/resources/robots'/robot_id
    if robot_id is None:robot_id=directory.name
    profile=json.loads((directory/'robot_config.json').read_text())
    CONFIG=directory/profile['graspgenx_config']
    # Descriptor paths follow Robot API conventions: robot package, not the
    # nested graspgenx directory. Do not depend on the server working directory.
    data=local_record(json.loads(CONFIG.read_text()),directory)
    data['source_urdf']=str(local_path(data['source_urdf'],directory))
    data['source_sha256']={str(local_path(p,directory)):digest for p,digest in data['source_sha256'].items()}
    for p,expected in data['source_sha256'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Stale gripper descriptor; explicitly derive, validate and publish a new candidate')
    return data

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-id',default=None)
    parser.add_argument('--output',type=Path,required=True,help='New descriptor candidate; does not replace a publication')
    args=parser.parse_args()
    data=derive(args.robot_id)
    with args.output.open('x') as stream:
        stream.write(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))
