"""Paired reference-mesh/sphere static workspace sampling for arbitrary scalar-joint trees."""
import itertools
import json
import struct
import subprocess
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from .model import save
from .pipeline import load_bundle
from .build import exclusion_pairs,write_srdf


def evaluate(args,directory,lab):
    model,records,manifest=load_bundle(args['model_dir']);model.require_scalar_joints();directory=Path(directory)
    if args['end_effector'] not in model.links:raise ValueError('Unknown end_effector link')
    N=args['samples'];names=[j['name'] for j in model.independent];lo=np.array([j['lower'] for j in model.independent]);hi=np.array([j['upper'] for j in model.independent]);q=lo+(hi-lo)*qmc.Sobol(len(names),scramble=True,seed=args['seed']).random_base2(int(np.ceil(np.log2(N))))[:N]
    for name,value in args['fixed_joints'].items():
        if name not in names or not np.isfinite(value):raise ValueError('Invalid fixed joint')
        k=names.index(name)
        if not lo[k]<=value<=hi[k]:raise ValueError('Fixed joint outside limits')
        q[:,k]=value
    expanded=model.coupling.expand(dict(zip(names,q.T)))
    ts={model.root:np.broadcast_to(np.eye(4),(N,4,4)).copy()}
    for j in model.ordered:
        t=np.broadcast_to(j['transform'],(N,4,4)).copy()
        if j['type']!='fixed':
            motion=np.broadcast_to(np.eye(4),(N,4,4)).copy();value=expanded[j['name']]
            if j['type']=='revolute':motion[:,:3,:3]=Rotation.from_rotvec(value[:,None]*j['axis']).as_matrix()
            else:motion[:,:3,3]=value[:,None]*j['axis']
            t=t@motion
        ts[j['child']]=ts[j['parent']]@t
    for idx in [0,N-1]:
        scalar=model.fk(dict(zip(names,q[idx])))
        if not all(np.allclose(scalar[n],ts[n][idx]) for n in model.links):raise ValueError('Batch/scalar FK disagreement')
    excluded=exclusion_pairs(model,args.get('srdf'),args['exclusion_policy']);write_srdf(model,excluded,directory/'robot.srdf')
    geo=[];enclosures=[]
    for g in model.geometries:
        if not g['mesh'].is_watertight:
            if args.get('open_mesh_reference','reject')!='convex_hull':
                raise ValueError('Mesh self-collision/containment reference requires watertight collision geometry; opt in to an explicitly conservative convex-hull reference if appropriate')
            g=dict(g);original=g['mesh'];hull=original.convex_hull
            # Every source vertex must lie inside every oriented hull face.
            worst=float(np.max(original.vertices@hull.face_normals.T-np.sum(hull.triangles_center*hull.face_normals,axis=1)))
            if not hull.is_watertight or worst>1e-8:raise ValueError('Invalid conservative hull reference')
            enclosures.append(dict(link=g['link'],collision_index=g['index'],method='convex_hull_of_original_collision_vertices',maximum_vertex_outside_m=worst,reference_volume_m3=float(hull.volume)))
            g['mesh']=hull
        for component in g['mesh'].split(only_watertight=False):
            if not component.is_watertight:raise ValueError('Non-watertight component')
            geo.append(dict(link=g['link'],mesh=component))
    pairs=[(i,j) for i,j in itertools.combinations(range(len(geo)),2) if geo[i]['link']!=geo[j]['link'] and frozenset((geo[i]['link'],geo[j]['link'])) not in excluded]
    poses=np.stack([ts[g['link']][:,:3,:] for g in geo],axis=1);minimum=np.zeros((N,len(geo),3));maximum=minimum.copy()
    for k,g in enumerate(geo):
        verts=g['mesh'].convex_hull.vertices
        for start in range(0,N,128):
            t=ts[g['link']][start:start+128];v=np.einsum('nij,vj->nvi',t[:,:3,:3],verts)+t[:,None,:3,3];minimum[start:start+128,k]=v.min(1);maximum[start:start+128,k]=v.max(1)
    input_path=directory/'oracle.bin'
    with input_path.open('wb') as f:
        f.write(struct.pack('<III',N,len(geo),len(pairs)));np.asarray(pairs,dtype='<u4').tofile(f)
        for g in geo:
            m=g['mesh'];f.write(struct.pack('<II',len(m.vertices),len(m.faces)));np.asarray(m.vertices,dtype='<f8').tofile(f);np.asarray(m.faces,dtype='<u4').tofile(f)
        poses.astype('<f8').tofile(f)
    subprocess.run([str(lab/'output/mesh_self_oracle'),str(input_path),str(directory/'self.bin')],check=True)
    mesh_self=np.fromfile(directory/'self.bin',dtype=np.uint8).astype(bool)
    if len(mesh_self)!=N:raise ValueError('Invalid Coal output')
    for a,b in pairs:
        for outer,inner in [(a,b),(b,a)]:
            idx=np.flatnonzero(mesh_self&np.all(minimum[:,inner]>=minimum[:,outer]-1e-10,axis=1)&np.all(maximum[:,inner]<=maximum[:,outer]+1e-10,axis=1))
            if len(idx):
                it=ts[geo[inner]['link']][idx];p=np.einsum('nij,j->ni',it[:,:3,:3],geo[inner]['mesh'].vertices[0])+it[:,:3,3];ot=ts[geo[outer]['link']][idx];local=np.einsum('nji,nj->ni',ot[:,:3,:3],p-ot[:,:3,3]);mesh_self[idx[geo[outer]['mesh'].contains(local)]]=False
    centers={};radii={}
    for r in records:
        s=np.array(r['spheres']);t=ts[r['link']];centers[r['link']]=np.einsum('nij,vj->nvi',t[:,:3,:3],s[:,:3])+t[:,None,:3,3];radii[r['link']]=s[:,3]
    sphere_self=np.ones(N,bool)
    for a,b in itertools.combinations(centers,2):
        if frozenset((a,b)) in excluded:continue
        for start in range(0,N,128):
            ca,cb=centers[a][start:start+128],centers[b][start:start+128];distance=np.linalg.norm(ca[:,:,None,:]-cb[:,None,:,:],axis=-1);sphere_self[start:start+128]&=~np.any(distance<=radii[a][None,:,None]+radii[b][None,None,:],axis=(1,2))
    eef=ts[args['end_effector']][:,:3,3];voxel=np.floor(eef/args['voxel_m']).astype(np.int64);rows=[];masks={}
    for i,scene in enumerate(args['scenes']):
        me=np.ones(N,bool);se=np.ones(N,bool)
        for plane in scene['planes']:
            normal=np.asarray(plane['normal']);length=np.linalg.norm(normal)
            if not np.isfinite(length) or length<=0 or not np.isfinite(plane['offset']):raise ValueError('Invalid plane normal/offset')
            normal=normal/length;offset=plane['offset']/length
            if not set(plane['ignored_links']).issubset(model.links):raise ValueError('Unknown ignored_links')
            for g in geo:
                if g['link'] in plane['ignored_links']:continue
                verts=g['mesh'].convex_hull.vertices
                for start in range(0,N,128):
                    t=ts[g['link']][start:start+128];local_normal=np.einsum('nji,j->ni',t[:,:3,:3],normal);support=(local_normal@verts.T).min(1)+t[:,:3,3]@normal;me[start:start+128]&=support>=offset-1e-9
            for name,c in centers.items():
                if name not in plane['ignored_links']:se&=(c@normal-radii[name]).min(1)>=offset-1e-9
        reference=mesh_self&me;pred=sphere_self&se;kept=reference&pred;reference_voxels=len(np.unique(voxel[reference],axis=0));retained=len(np.unique(voxel[kept],axis=0));count=int(reference.sum());fp=int((reference&~pred).sum());fn=int((pred&~reference).sum())
        rows.append(dict(scene=scene['name'],reference_states=count,retained_states=int(kept.sum()),false_positive_states=fp,false_negative_states=fn,configuration_loss_pct=100*fp/count if count else None,reference_voxels=reference_voxels,retained_voxels=retained,workspace_loss_pct=100*(1-retained/reference_voxels) if reference_voxels else None,reference_sampled_volume_m3=reference_voxels*args['voxel_m']**3))
        masks[f'scene_{i}_reference']=reference;masks[f'scene_{i}_accepted']=pred
    np.savez_compressed(directory/'states.npz',q=q,eef=eef,**masks)
    protocol={k:v for k,v in args.items() if k!='model_dir'};protocol['srdf_pairs']=sorted(sorted(p) for p in excluded);protocol['source_urdf_sha256']=manifest['source']['urdf_sha256'];protocol['assets']=manifest['source']['assets']
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();protocol['reference_enclosures']=enclosures;fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();result=dict(reference_enclosures=enclosures,protocol=protocol,comparison_fingerprint=fingerprint,model_spheres_sha256=manifest['spheres_sha256'],summary=rows,limitations=['Explicit convex-hull references enclose open source meshes; reported losses and unsafe accepts refer to that conservative validation surrogate, not exact original solids.' if enclosures else 'All reference collision meshes were closed.', 'Static sampled position workspace, free orientation; not path-connected reachability or exact continuous volume.','Joint samples are not uniformly distributed in Cartesian space. Repeat at several seeds/sample counts/voxel sizes.','Cylinder/sphere primitive mesh reference is a circumscribed approximation; mesh URDF inputs retain original triangles.','Only compare identical comparison_fingerprint; zero reference states produces null metrics, not zero loss.'])
    save(directory/'workspace.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(max(6,len(rows)*1.5),4));bars=ax.bar(range(len(rows)),[r['workspace_loss_pct'] or 0 for r in rows],color='#168399');ax.set_xticks(range(len(rows)),[r['scene'] for r in rows],rotation=20);ax.set_ylabel('Sampled position-workspace loss (%)');ax.bar_label(bars,labels=['N/A' if r['workspace_loss_pct'] is None else f'{r["workspace_loss_pct"]:.2f}' for r in rows]);fig.tight_layout();fig.savefig(directory/'workspace.png',dpi=150);plt.close(fig)
    return dict(report=str(directory/'workspace.json'),image=str(directory/'workspace.png'),comparison_fingerprint=fingerprint,summary=rows)
