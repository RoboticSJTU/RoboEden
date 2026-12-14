"""Agent-directed local geometry edits; no automatic filling of semantic openings."""
import hashlib,json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from .contracts import RepairPlan
from .jobs import save

def load(path):
    mesh=trimesh.load(path,force='scene').to_mesh()
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():raise ValueError('Mesh must contain finite triangles')
    return mesh

def welded(mesh):
    result=mesh.copy();result.merge_vertices(merge_tex=True,merge_norm=True)
    result.update_faces(result.nondegenerate_faces());result.remove_unreferenced_vertices()
    return result

def inspect(path):
    path=Path(path);m=load(path);w=welded(m);parts=w.split(only_watertight=False)
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'vertices':len(m.vertices),'faces':len(m.faces),'bounds_local_m':m.bounds.tolist(),'span_local_m':m.extents.tolist(),
        'watertight_after_seam_weld':bool(w.is_watertight),'components':len(parts),'euler_number':int(w.euler_number),
        'closed_surface_genus_sum':int((2*len(parts)-w.euler_number)//2) if w.is_watertight else None,
        'volume_m3':float(w.volume),'coordinates':'input mesh local; caller must provide metric units'}

def frame(edit):
    axis=np.asarray(edit.axis,float);axis/=np.linalg.norm(axis)
    u=np.asarray(edit.radial_u,float);u-=axis*(u@axis)
    if np.linalg.norm(u)<1e-8:raise ValueError('radial_u cannot be parallel to axis')
    u/=np.linalg.norm(u);return np.stack([u,np.cross(axis,u),axis],1)

def recolor(mesh,source):
    # Transfer UV by closest source triangle, retaining the embedded material.
    # SAPIEN's GLB loader does not reliably display vertex-only COLOR_0 meshes.
    from PIL import Image
    if source.visual.kind=='texture':
        # Preserve discontinuous UV seams with one mapping per output face.
        # A shared vertex cannot carry both UV values at an atlas seam.
        _,_,tri=trimesh.proximity.closest_point(source,mesh.triangles_center)
        positions=mesh.triangles.reshape(-1,3);tri=np.repeat(tri,3)
        bary=trimesh.triangles.points_to_barycentric(source.triangles[tri],positions)
        bary=np.clip(bary,0,1);bary/=bary.sum(1,keepdims=True)
        uv=(source.visual.uv[source.faces[tri]]*bary[:,:,None]).sum(1)
        mesh.vertices=positions;mesh.faces=np.arange(len(positions)).reshape(-1,3)
        mesh.visual=trimesh.visual.TextureVisuals(uv=uv,material=source.visual.material.copy())
    else:
        colors=source.visual.vertex_colors
        idx=cKDTree(source.vertices).query(mesh.vertices)[1];colors=colors[idx]
        side=int(np.ceil(np.sqrt(len(colors))));texture=np.full((side,side,4),255,np.uint8)
        texture.reshape(-1,4)[:len(colors)]=colors
        row,col=np.divmod(np.arange(len(colors)),side)
        uv=np.c_[(col+.5)/side,1-(row+.5)/side]
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(texture),roughnessFactor=.8,metallicFactor=0.)
        mesh.visual=trimesh.visual.TextureVisuals(uv=uv,material=material)

def apply_plan(mesh_path,plan,output):
    plan=RepairPlan.model_validate(plan);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if plan.action!='repair':raise ValueError('No repair requested by plan')
    source=load(mesh_path);mesh=source.copy();edits=[]
    for edit in plan.operations:
        B=frame(edit);c=np.asarray(edit.center);local=(mesh.vertices-c)@B
        if edit.kind=='cut_elliptic_cylinder':
            solid=welded(mesh)
            if not solid.is_watertight:raise ValueError('Boolean requires a closed source after seam welding; supply an explicit repaired candidate, never blind fill_holes')
            cutter=trimesh.creation.cylinder(radius=1,height=edit.axial_max-edit.axial_min,sections=96)
            cutter.vertices[:,:2]*=[edit.radius_u,edit.radius_v]
            cutter.vertices[:,2]+=(edit.axial_max+edit.axial_min)/2
            cutter.vertices=cutter.vertices@B.T+c
            mesh=trimesh.boolean.difference([solid,cutter],engine='manifold',check_volume=True)
            if mesh is None or not len(mesh.faces):raise ValueError('Cut removed the entire mesh')
            recolor(mesh,source)
            count=len(mesh.faces)
        else:
            radius=np.linalg.norm(local[:,:2],axis=1)
            selected=(local[:,2]>=edit.axial_min)&(local[:,2]<=edit.axial_max)&(radius<=edit.selection_radius)
            if selected.sum()<3:raise ValueError('No sufficient vertices in circularization region')
            weights=selected.astype(float)
            if edit.feather>0:
                dist=np.minimum.reduce([local[:,2]-edit.axial_min,edit.axial_max-local[:,2],edit.selection_radius-radius])
                weights*=np.clip(dist/edit.feather,0,1)
            change=local.copy();change[:,0]*=edit.target_radius/edit.radius_u;change[:,1]*=edit.target_radius/edit.radius_v
            moved=local+(change-local)*weights[:,None];mesh.vertices=moved@B.T+c;count=int(selected.sum())
        edits.append({'kind':edit.kind,'affected_vertices_or_faces':count})
    if not np.isfinite(mesh.vertices).all():raise ValueError('Edit produced invalid vertices')
    mesh.export(output/'candidate.glb')
    before=inspect(mesh_path);after=inspect(output/'candidate.glb')
    if before['watertight_after_seam_weld'] and not after['watertight_after_seam_weld']:raise ValueError('Repair broke source watertightness')
    result={'complete':True,'source':before,'candidate':after,'plan':plan.model_dump(),'edits':edits,
        'quality_accepted':False,'texture_note':'Boolean edits project new vertices onto source triangles to transfer UV/material; cut walls may stretch texture. Circularization preserves UV.',
        'candidate_mesh':str((output/'candidate.glb').resolve())}
    save(output/'repair.json',result);return result

def compare(source,candidate,observed=None,T_world_object=None):
    a=inspect(source);b=inspect(candidate);m=load(candidate)
    result={'source':a,'candidate':b,'positive_volume':b['volume_m3']>0,'finite':True,
        'watertight_preserved':not a['watertight_after_seam_weld'] or b['watertight_after_seam_weld']}
    if observed:
        cloud=np.load(observed)['points'];T=np.asarray(T_world_object,float)
        if T.shape!=(4,4):raise ValueError('Observed world points require T_world_object 4x4')
        for key,path in [('before',source),('after',candidate)]:
            samples,_=trimesh.sample.sample_surface(load(path),20000,seed=42);samples=samples@T[:3,:3].T+T[:3,3]
            d=cKDTree(samples).query(cloud)[0]
            result[key+'_observed_distance_mm']={'median':float(np.median(d)*1000),'p90':float(np.percentile(d,90)*1000)}
    result['geometry_valid']=result['watertight_preserved'] and result['positive_volume']
    return result

def clearance(mesh_paths,origins,directions,max_distance_m):
    origins=np.asarray(origins,float);directions=np.asarray(directions,float)
    if origins.ndim!=2 or origins.shape[1]!=3 or directions.shape!=origins.shape or not 1<=len(origins)<=128:raise ValueError('origins/directions must be matching [N,3], N=1..128')
    if not np.isfinite(origins).all() or not np.isfinite(directions).all() or not np.isfinite(max_distance_m) or max_distance_m<=0:raise ValueError('Need finite rays and positive distance')
    norms=np.linalg.norm(directions,axis=1)
    if np.any(norms<1e-8):raise ValueError('Ray directions cannot be zero')
    directions=directions/norms[:,None];nearest=np.full(len(origins),np.inf)
    for path in mesh_paths:
        locations,ray,_=load(path).ray.intersects_location(origins,directions,multiple_hits=True)
        if len(ray):
            distance=np.linalg.norm(locations-origins[ray],axis=1);np.minimum.at(nearest,ray,distance)
    return {'blocked':(nearest<=max_distance_m).tolist(),'nearest_hit_m':[float(x) if np.isfinite(x) else None for x in nearest],
        'all_sampled_rays_clear':bool(np.all(nearest>max_distance_m)),'max_distance_m':max_distance_m,
        'scope':'sampled zero-radius ray segments in shared mesh-local metres; not volumetric finger or grasp clearance'}
