"""Actual SAPIEN renders in six labelled metric local-frame directions."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .jobs import save

def previews(mesh_path,output,units="metres"):
    from roboeden_sapien import Scene,SceneConfig,CameraConfig,ObjectConfig
    import trimesh
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    mesh=trimesh.load(mesh_path,force='scene').to_mesh();center=mesh.bounds.mean(0);span=float(mesh.extents.max())
    if span<=0:raise ValueError('Zero-size mesh')
    directions=[('front -Z',[0,0,-1]),('back +Z',[0,0,1]),('right +X',[1,0,0]),('left -X',[-1,0,0]),('top +Y',[0,1,0]),('bottom -Y',[0,-1,0])]
    atlas=Image.new('RGB',(1536,1080),'white');draw=ImageDraw.Draw(atlas);views=[]
    with Scene(SceneConfig(ground=False)) as scene:
        builder=scene.native.create_actor_builder()
        builder.add_visual_from_file(str(Path(mesh_path).resolve()))
        builder.build_static(name='inspected_mesh')
        for i,(name,direction) in enumerate(directions):
            pos=center+np.asarray(direction)*span*2.0
            # Choose stable camera up independently of the world Z axis.
            forward=(center-pos)/np.linalg.norm(center-pos);up=np.array([0,1.,0])
            if abs(forward@up)>.9:up=np.array([0,0,1.])
            right=np.cross(forward,up);right/=np.linalg.norm(right);down=np.cross(forward,right)
            T=np.eye(4);T[:3,:3]=np.stack([right,down,forward],1);T[:3,3]=pos
            camera=scene.add_camera(CameraConfig(name=f'view{i}',K=[[700,0,256],[0,700,256],[0,0,1]],width=512,height=512,T_parent_camera=T.tolist()))
            obs=scene.capture_observation([f'view{i}'])[f'view{i}'];image=Image.fromarray(obs.rgb)
            dest=output/f'view_{i}.png';image.save(dest);atlas.paste(image,((i%3)*512,(i//3)*540));draw.text(((i%3)*512+8,(i//3)*540+516),name,fill='black')
            views.append({'label':name,'path':str(dest.resolve()),'T_local_camera':T.tolist()})
    atlas.save(output/'views.jpg',quality=95);save(output/'views.json',{'views':views,'coordinates':'mesh local coordinates, '+units,'bounds':mesh.bounds.tolist()})
    return {'contact':str((output/'views.jpg').resolve()),'views':views}
