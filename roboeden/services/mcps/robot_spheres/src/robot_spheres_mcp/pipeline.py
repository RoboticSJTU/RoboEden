"""Generation, explicit edits, fixed-assembly coverage, and independent diagnostics."""
import copy
import json
import sys
from pathlib import Path
import numpy as np
import trimesh
from .model import Model, save, digest, validate_spheres, sphere_gap, group_spheres
from .paths import local_record
from .containment import validate_inner


def load_bundle(folder):
    folder=Path(folder).resolve();manifest=local_record(json.loads((folder/'manifest.json').read_text()),folder)
    model=Model(manifest['source_urdf'],manifest['package_map'])
    if model.metadata()['urdf_sha256']!=manifest['source']['urdf_sha256']:
        raise ValueError('Source URDF changed since bundle creation; regenerate instead of using stale geometry')
    for file,sha in manifest['source']['assets'].items():
        if digest(file)!=sha:raise ValueError(f'Source asset changed: {file}')
    if digest(folder/'robot_spheres.urdf')!=manifest['sphere_urdf_sha256']:
        raise ValueError('Bundle sphere URDF changed since validation; create a new candidate')
    records=json.loads((folder/'spheres.json').read_text());validate_spheres(model,records)
    if digest(folder/'spheres.json')!=manifest['spheres_sha256']:
        raise ValueError('Bundle spheres were edited in place; pass an external override JSON to start_refinement')
    return model,records,manifest


def certify(model,records,repair=True,edge_m=.001,margin_m=.0001,inner_links=(),inner_margin_m=.00001):
    """Finite float64 mesh-surface certificate, using only rigid support from other links."""
    inner = validate_inner(model,records,inner_links,inner_margin_m)
    if not inner['certified']:
        return dict(certified=False,policy_certified=False,inner_containment=inner,reason='Inner sphere protrudes; radius repair is forbidden on grasping links')
    bylink={r['link']:r for r in records};audit=[]
    for geometry in model.geometries:
        if geometry['link'] in inner_links:continue
        name=geometry['link'];own=np.array(bylink[name]['spheres']);before=own[:,3].copy()
        # own radii may grow; neighbor radii never shrink during this pass.
        all_s=group_spheres(model,records,name)
        pending=geometry['mesh'].triangles.copy();accepted=0;repairs=0;depth=0;budget=0
        primitive=geometry['analytic_sphere']
        if primitive is not None and np.any(np.linalg.norm(all_s[:,:3]-primitive[:3],axis=1)+primitive[3]<=all_s[:,3]):
            audit.append(dict(link=name,collision_index=geometry['index'],analytic_sphere_containment=True,repairs=0,certified=True));continue
        while len(pending):
            children=[];budget+=len(pending)
            if budget>2_000_000 or depth>30:raise ValueError(f'Certificate subdivision budget exceeded for {name}')
            for start in range(0,len(pending),128):
                triangles=pending[start:start+128]
                cost=(np.linalg.norm(triangles[:,None,:,:]-all_s[None,:,None,:3],axis=-1).max(2)-all_s[None,:,3]).min(1)
                good=cost<=-1e-10;accepted+=int(good.sum())
                for tri in triangles[~good]:
                    lengths=np.linalg.norm(tri-np.roll(tri,-1,axis=0),axis=1)
                    if lengths.max()<=edge_m:
                        if not repair:return dict(certified=False,failed_link=name,reason='Uncovered triangle at minimum subdivision scale',audit=audit)
                        cost=np.linalg.norm(tri[None,:,:]-own[:,None,:3],axis=2).max(1)-own[:,3];i=int(cost.argmin());own[i,3]+=max(0,float(cost[i]))+margin_m;repairs+=1;accepted+=1
                        bylink[name]['spheres']=own.tolist();all_s=group_spheres(model,records,name)
                    else:
                        a=int(lengths.argmax());b=(a+1)%3;c=(a+2)%3;mid=(tri[a]+tri[b])/2;children.extend([[tri[a],mid,tri[c]],[mid,tri[b],tri[c]]])
            pending=np.asarray(children);depth+=1
        audit.append(dict(link=name,collision_index=geometry['index'],certified=True,leaves=accepted,repairs=repairs,max_radius_increase_m=float(np.max(own[:,3]-before))))
    return dict(certified=not bool(inner_links),policy_certified=True,inner_containment=inner,scope='Outer links: float64 triangle-surface containment by own or fixed-connected spheres. Explicit inner links: sphere containment only, NOT surface/solid coverage. No continuous-path/roundoff proof.',audit=audit)


def prune_fixed(model,records,samples=5000):
    """Use sample screening then a non-repairing surface certificate for each deletion."""
    audit=[];meshes={n:[g['mesh'] for g in model.geometries if g['link']==n] for n in {g['link'] for g in model.geometries}}
    points={n:np.vstack([np.vstack([m.vertices,trimesh.sample.sample_surface(m,samples,seed=900+i)[0]]) for i,m in enumerate(ms)]) for n,ms in meshes.items()}
    frames=model.rigid_frames()
    for row in records:
        group=frames[row['link']][0]
        if sum(frames[r['link']][0]==group for r in records)<2:continue
        for i in reversed(range(len(row['spheres']))):
            if len(row['spheres'])<=1:break
            removed=row['spheres'].pop(i)
            ok=all(np.max(sphere_gap(points[n],group_spheres(model,records,n)))<=0 for n in points if frames[n][0]==group)
            if ok:ok=certify(model,records,repair=False)['certified']
            if ok:audit.append(dict(link=row['link'],index_at_removal=i,sphere=removed))
            else:row['spheres'].insert(i,removed)
    return audit


def diagnostics(model,records,directory,samples=10000,seed=20261009,inner_links=()):
    """Fresh per-geometry surface samples, whole fixed-assembly coverage, and volume samples."""
    directory=Path(directory);bylink={r['link']:r for r in records};rows=[]
    for i,g in enumerate(model.geometries):
        mesh=g['mesh'];p=trimesh.sample.sample_surface(mesh,samples,seed=seed+i)[0]
        if g['analytic_sphere'] is not None:
            rng=np.random.default_rng(seed+i);u=rng.normal(size=(samples,3));u/=np.linalg.norm(u,axis=1)[:,None];p=u*g['analytic_sphere'][3]+g['analytic_sphere'][:3]
        own=sphere_gap(p,bylink[g['link']]['spheres']);union=sphere_gap(p,group_spheres(model,records,g['link']))
        row=dict(link=g['link'],collision_index=g['index'],samples=samples,local_surface_misses=int((own>1e-6).sum()),rigid_union_surface_misses=int((union>1e-6).sum()),max_exposed_gap_m=float(max(0,union.max())),watertight=bool(mesh.is_watertight))
        rng=np.random.default_rng(seed+1000+i);p=rng.uniform(mesh.bounds[0],mesh.bounds[1],(samples,3))
        if mesh.is_watertight:
            inside=(np.linalg.norm(p-np.array(g['analytic_sphere'][:3]),axis=1)<=g['analytic_sphere'][3]) if g['analytic_sphere'] is not None else mesh.contains(p);gap=sphere_gap(p[inside],group_spheres(model,records,g['link']));row.update(solid_samples=int(inside.sum()),rigid_union_solid_misses=int((gap>1e-6).sum()))
        else:row.update(solid_samples=None,rigid_union_solid_misses=None)
        rows.append(row)
    frames=model.rigid_frames();volumes=[]
    for index,group in enumerate(sorted({frames[g['link']][0] for g in model.geometries})):
        geometries=[g for g in model.geometries if frames[g['link']][0]==group];ms=[];ss=[]
        for g in geometries:
            m=g['mesh'].copy();m.apply_transform(frames[g['link']][1]);ms.append(m)
        for r in records:
            if frames[r['link']][0]!=group:continue
            s=np.array(r['spheres']);t=frames[r['link']][1];s[:,:3]=s[:,:3]@t[:3,:3].T+t[:3,3];ss.extend(s)
        s=np.array(ss);v=np.vstack([m.vertices for m in ms]);lo=np.minimum(v.min(0),(s[:,:3]-s[:,3,None]).min(0));hi=np.maximum(v.max(0),(s[:,:3]+s[:,3,None]).max(0));p=np.random.default_rng(seed+2000+index).uniform(lo,hi,(samples*5,3));pred=sphere_gap(p,s)<=0
        if all(m.is_watertight for m in ms):
            truth=np.zeros(len(p),bool)
            for g,m in zip(geometries,ms):
                if g['analytic_sphere'] is not None:
                    t=frames[g['link']][1];sp=g['analytic_sphere'];center=t[:3,:3]@sp[:3]+t[:3,3];truth|=np.linalg.norm(p-center,axis=1)<=sp[3]
                else:truth|=m.contains(p)
            scale=float(np.prod(hi-lo));volumes.append(dict(group=group,samples=len(p),mesh_volume_m3=float(truth.mean()*scale),sphere_volume_m3=float(pred.mean()*scale),intersection_m3=float((truth&pred).mean()*scale),union_m3=float((truth|pred).mean()*scale),solid_misses=int((truth&~pred).sum())))
    summary=dict(sphere_count=sum(len(r['spheres']) for r in records),surface_samples=sum(r['samples'] for r in rows),exposed_surface_misses=sum(r['rigid_union_surface_misses'] for r in rows),solid_misses=sum(r['rigid_union_solid_misses'] or 0 for r in rows),solid_check_complete=all(r['solid_samples'] is not None and r['solid_samples']>0 for r in rows))
    summary['inner_links']=list(inner_links)
    summary['outer_exposed_surface_misses']=sum(row['rigid_union_surface_misses'] for row in rows if row['link'] not in inner_links)
    summary['outer_solid_misses']=sum(row['rigid_union_solid_misses'] or 0 for row in rows if row['link'] not in inner_links)
    if volumes:
        denom=sum(r['mesh_volume_m3'] for r in volumes);summary['rigid_component_volume_ratio']=sum(r['sphere_volume_m3'] for r in volumes)/denom if denom else None
    report=dict(summary=summary,seed=seed,links=rows,rigid_volumes=volumes,limitations=['Finite sampling; surface certificate stored separately.','Volumes sum rigid components, not pose-dependent whole robot union.','No inference that cross-link coverage preserves self-collision filters.','Workspace and collision false positives require a scene evaluation.'])
    save(directory/'quality.json',report);render_sections(model,records,directory/'sections.png')
    return report


def render_sections(model,records,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    links=list(dict.fromkeys(g['link'] for g in model.geometries));pages=[]
    for offset in range(0,len(links),8):
        selected=links[offset:offset+8];fig,axes=plt.subplots(len(selected),3,figsize=(12,3*len(selected)),squeeze=False)
        for i,link in enumerate(selected):
            meshes=[g['mesh'] for g in model.geometries if g['link']==link];center=np.vstack([m.vertices for m in meshes]).mean(0);s=group_spheres(model,records,link)
            for axis in range(3):
                ax=axes[i,axis];dims=[k for k in range(3) if k!=axis];normal=np.eye(3)[axis]
                for m in meshes:
                    section=m.section(plane_origin=center,plane_normal=normal)
                    if section is not None:
                        for p in section.discrete:ax.plot(p[:,dims[0]],p[:,dims[1]],'k-',lw=1.2)
                for sphere in s:
                    d=sphere[axis]-center[axis]
                    if abs(d)<=sphere[3]:ax.add_patch(Circle(sphere[dims],np.sqrt(max(0,sphere[3]**2-d*d)),color='#168399',alpha=.16))
                ax.autoscale_view();ax.set_aspect('equal');ax.set_title(f'{link}\nnormal {"XYZ"[axis]}');ax.set_xlabel('m');ax.grid(alpha=.15)
        fig.suptitle('Black: source collision section | teal: fixed-assembly sphere section');fig.tight_layout();target=path if offset==0 else path.with_stem(path.stem+f'_{offset//8+1}');fig.savefig(target,dpi=125);plt.close(fig);pages.append(str(target))
    return pages


def finish_bundle(model,records,directory,parameters,certificate,parent=None,edits=None):
    validate_spheres(model,records);directory=Path(directory)
    save(directory/'spheres.json',records);model.write_spheres(records,directory/'robot_spheres.urdf')
    (directory/'source.urdf').write_bytes(model.path.read_bytes())
    save(directory/'certificate.json',certificate)
    if edits is not None:save(directory/'edits.json',edits)
    quality=diagnostics(model,records,directory,samples=parameters.get('evaluation_samples',10000),seed=parameters.get('evaluation_seed',20261009),inner_links=parameters.get('inner_links',[]))
    manifest=dict(schema_version=1,source_urdf=str(model.path),package_map=model.package_map,source=model.metadata(),parameters=parameters,parent=parent,spheres_sha256=digest(directory/'spheres.json'),sphere_urdf_sha256=digest(directory/'robot_spheres.urdf'),joint_order_note='urdf_joint_order is input XML order; kernel_joint_order is reported only after Cricket generation. Map by name, never assume these match.',visual_assets='Visual mesh references resolved to absolute originals; original assets must remain available.')
    save(directory/'manifest.json',manifest)
    return dict(model_dir=str(directory),spheres_json=str(directory/'spheres.json'),urdf=str(directory/'robot_spheres.urdf'),quality=quality['summary'],surface_certified=certificate['certified'],policy_certified=certificate.get('policy_certified',certificate['certified']),images=[str(p) for p in sorted(directory.glob('sections*.png'))])


def policy_certificate(model,records,parameters):
    if parameters.get('inner_links') and parameters.get('prune_fixed'):
        raise ValueError('Fixed pruning is not supported with inner links')
    return certify(model,records,repair=parameters['repair'],edge_m=parameters['certificate_edge_m'],
                   margin_m=parameters['repair_margin_m'],inner_links=parameters.get('inner_links',[]),
                   inner_margin_m=parameters.get('inner_margin_m',.00001))


def generate(args,directory,lab):
    model=Model(args['urdf'],args.get('package_map'));parameters=args['options'];records=[]
    if args.get('initial_spheres_json'):
        records=json.loads(Path(args['initial_spheres_json']).read_text());validate_spheres(model,records)
        certificate=policy_certificate(model,records,parameters)
        return finish_bundle(model,records,directory,parameters,certificate,edits=dict(imported_spheres=args['initial_spheres_json']))
    if parameters.get('inner_links'):raise ValueError('Inner links require explicitly fitted seed spheres; Foam outer repair is not an inner fitter')
    sys.path.insert(0,str(lab/'vendor/foam-src'));import foam
    for index,g in enumerate(model.geometries):
        print('Spherizing',g['link'],g['index'],flush=True)
        if g['analytic_sphere'] is not None:spheres=[g['analytic_sphere']]
        else:
            p=dict(method='medial',depth=1,branch=parameters['spheres_per_collision'],numCover=2000,minCover=5,initSpheres=500,minSpheres=100,verify=True)
            result=foam.spherize_mesh(f'geometry_{index}',g['mesh'],spherization_kwargs=p,process_kwargs={'manifold_leaves':1000,'ratio':.2})[1]
            spheres=[[*s.origin,float(s.radius)] for s in result.spheres]
        row=next((r for r in records if r['link']==g['link']),None)
        if row is None:row=dict(link=g['link'],spheres=[]);records.append(row)
        row['spheres'].extend(spheres)
    validate_spheres(model,records)
    certificate=certify(model,records,edge_m=parameters['certificate_edge_m'],margin_m=parameters['repair_margin_m'])
    removed=prune_fixed(model,records) if parameters['prune_fixed'] else []
    if removed:certificate=certify(model,records,repair=False)
    return finish_bundle(model,records,directory,parameters,certificate,edits=dict(pruned=removed))


def refine(args,directory):
    model,records,manifest=load_bundle(args['model_dir']);before=copy.deepcopy(records)
    if args.get('override_json'):
        records=json.loads(Path(args['override_json']).read_text());validate_spheres(model,records)
    parameters=args['options']
    inherited=manifest['parameters'].get('inner_links',[])
    if inherited and set(parameters.get('inner_links',[]))!=set(inherited):
        raise ValueError('Refinement must explicitly preserve the parent inner-link policy')
    certificate=policy_certificate(model,records,parameters)
    removed=prune_fixed(model,records) if certificate['certified'] and parameters['prune_fixed'] else []
    if removed:certificate=certify(model,records,repair=False)
    return finish_bundle(model,records,directory,parameters,certificate,parent=args['model_dir'],edits=dict(before=before,after=records,pruned=removed,override_json=args.get('override_json')))
