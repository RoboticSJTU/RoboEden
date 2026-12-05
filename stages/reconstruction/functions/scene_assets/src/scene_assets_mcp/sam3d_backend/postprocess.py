"""Attribute-aware simplification and timed UV export of SAM 3D vertex-colored GLBs."""
from pathlib import Path
import ctypes, hashlib, json, os, time
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import trimesh
import torch
import xatlas
import open3d as o3d
from PIL import Image
from scipy.ndimage import distance_transform_edt
from pytorch3d.structures import Meshes
from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
from pytorch3d.ops import interpolate_face_attributes

RESOLUTION=2048
THREADS=4

def elapsed(start):
    return time.perf_counter()-start

def ray_scene(vertices,faces):
    scene=o3d.t.geometry.RaycastingScene(nthreads=THREADS)
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices,np.float32)),
                        o3d.core.Tensor(np.asarray(faces,np.uint32)))
    return scene

def simplify(raw, library):
    factor = 10
    start=time.perf_counter()
    vertices=np.ascontiguousarray(raw.vertices,dtype=np.float32)
    indices=np.ascontiguousarray(raw.faces.reshape(-1),dtype=np.uint32)
    attrs=np.ascontiguousarray(np.c_[raw.vertex_normals,raw.visual.vertex_colors[:,:3]/255.],dtype=np.float32)
    weights=np.array([.5,.5,.5,1.,1.,1.],dtype=np.float32)
    dest=np.empty_like(indices)
    lib=ctypes.CDLL(str(library))
    fn=lib.meshopt_simplifyWithAttributes
    ptr=ctypes.c_void_p; size=ctypes.c_size_t
    fn.argtypes=[ptr,ptr,size,ptr,size,size,ptr,size,ptr,size,ptr,size,
                 ctypes.c_float,ctypes.c_uint,ctypes.POINTER(ctypes.c_float)]
    fn.restype=size
    error=ctypes.c_float()
    target=int(len(raw.faces)/factor)*3
    options=(1<<7)|(1<<8) # PreserveFolds + ErrorClamped; no component pruning.
    count=fn(dest.ctypes.data,indices.ctypes.data,len(indices),vertices.ctypes.data,len(vertices),
        vertices.strides[0],attrs.ctypes.data,attrs.strides[0],weights.ctypes.data,6,None,target,
        .02,options,ctypes.byref(error))
    old_ids,remap=np.unique(dest[:count],return_inverse=True)
    mesh=trimesh.Trimesh(vertices[old_ids],remap.reshape(-1,3),process=False,
        vertex_colors=raw.visual.vertex_colors[old_ids])
    return mesh,dict(seconds=elapsed(start),target_faces=target//3,actual_faces=len(mesh.faces),
        actual_factor=len(raw.faces)/len(mesh.faces),combined_relative_error=error.value,
        target_error=.02,attribute_weights=weights.tolist(),options=options)

@torch.inference_mode()
def bake_source_colors(raw,low,vmapping,faces,uv):
    """Rasterize low-poly UVs; sample original high-poly colors on nearest surface."""
    verts_ndc=np.c_[1.-2.*uv[:,0],2.*uv[:,1]-1.,np.ones(len(uv))].astype(np.float32)
    device=torch.device('cuda')
    m=Meshes(verts=[torch.from_numpy(verts_ndc).to(device)],
        faces=[torch.tensor(faces.astype(np.int64),device=device)])
    pix,_,bary,_=rasterize_meshes(m,image_size=RESOLUTION,blur_radius=0.,faces_per_pixel=1,
        bin_size=128,max_faces_per_bin=30000,perspective_correct=False,cull_backfaces=False)
    positions=torch.tensor(low.vertices[vmapping][faces],dtype=torch.float32,device=device)
    query=interpolate_face_attributes(pix,bary,positions)[0,:,:,0,:]
    valid=(pix[0,:,:,0]>=0).cpu().numpy()
    points=query[torch.from_numpy(valid).to(device)].cpu().numpy()
    torch.cuda.synchronize()
    scene=ray_scene(raw.vertices,raw.faces)
    source_colors=np.asarray(raw.visual.vertex_colors[:,:3],np.float32)
    colors=np.empty((len(points),3),np.uint8)
    max_projection=0.
    for a in range(0,len(points),131072):
        b=min(a+131072,len(points))
        hit=scene.compute_closest_points(o3d.core.Tensor(points[a:b]),nthreads=THREADS)
        ids=hit['primitive_ids'].numpy().astype(np.int64)
        ab=hit['primitive_uvs'].numpy()
        w=np.c_[1.-ab.sum(axis=1),ab]
        values=(source_colors[raw.faces[ids]]*w[:,:,None]).sum(axis=1)
        colors[a:b]=np.rint(np.clip(values,0,255)).astype(np.uint8)
        max_projection=max(max_projection,float(np.linalg.norm(hit['points'].numpy()-points[a:b],axis=1).max()))
    tex=np.zeros((RESOLUTION,RESOLUTION,3),np.uint8); tex[valid]=colors
    # Dilate into unused texels to avoid dark bilinear seams; UV islands stay untouched.
    nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True)
    tex[~valid]=tex[nearest[0][~valid],nearest[1][~valid]]
    del m,pix,bary,query,positions
    torch.cuda.empty_cache()
    return Image.fromarray(tex),dict(covered_texels=int(valid.sum()),
        coverage_fraction=float(valid.mean()),max_projection_distance_native=max_projection)

def export_textured(raw, output, library):
    """Fixed 10x simplification and 2048px UV texture export. Output must be new."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if not len(raw.faces) or not np.isfinite(raw.vertices).all() or raw.visual.kind!='vertex':
        raise ValueError('Need finite nonempty mesh with vertex colors')
    low,info=simplify(raw,library)
    if len(low.faces)>max(1,int(len(raw.faces)/10))+2:
        raise RuntimeError('Cannot reach 10x simplification within attribute error budget')
    if not len(low.faces):raise ValueError('Simplification produced an empty mesh')
    low.export(output/'reduced_vertex_color.glb')
    started=time.perf_counter()
    atlas=xatlas.Atlas();atlas.add_mesh(np.asarray(low.vertices,np.float32),np.asarray(low.faces,np.uint32))
    pack=xatlas.PackOptions();pack.resolution=RESOLUTION;pack.padding=4
    atlas.generate(pack_options=pack)
    mapping,faces,uv=atlas[0]
    if not np.array_equal(mapping[faces],low.faces):raise RuntimeError('UV mapping changed triangles')
    unwrap_seconds=elapsed(started);tick=time.perf_counter()
    texture,stats=bake_source_colors(raw,low,mapping,faces,uv)
    bake_seconds=elapsed(tick);tick=time.perf_counter()
    texture.save(output/'base_color.png')
    material=trimesh.visual.material.PBRMaterial(baseColorTexture=texture,
        baseColorFactor=[255,255,255,255],metallicFactor=0.,roughnessFactor=1.,doubleSided=True)
    mesh=trimesh.Trimesh(low.vertices[mapping],faces,process=False,vertex_normals=low.vertex_normals[mapping],
        visual=trimesh.visual.TextureVisuals(uv=uv,material=material))
    mesh.export(output/'model.glb')
    export_seconds=elapsed(tick);total=elapsed(started)
    loaded=trimesh.load(output/'model.glb',force='mesh',process=False)
    if loaded.visual.kind!='texture' or loaded.visual.material.baseColorTexture is None or len(loaded.faces)!=len(low.faces):
        raise RuntimeError('UV GLB verification failed')
    return dict(source_faces=len(raw.faces),faces=len(mesh.faces),vertices=len(mesh.vertices),
        simplification=info,uv_unwrap_seconds=unwrap_seconds,color_bake_seconds=bake_seconds,
        file_export_seconds=export_seconds,uv_export_total_seconds=total,
        texture_resolution=[RESOLUTION,RESOLUTION],texture_stats=stats,
        sha256=hashlib.sha256((output/'model.glb').read_bytes()).hexdigest())
