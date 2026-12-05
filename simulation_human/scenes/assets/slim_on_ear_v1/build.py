"""Build an upright Y-up, meter-scale on-ear headphone concept and studio views.
Run with Blender 4.5: blender -b -P build.py. Outputs are relative to this file.
"""
import bpy, bmesh, math, json
from mathutils import Vector
from pathlib import Path
from math import sin, cos, pi
OUT=Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
def mat(name,color,metal=0,rough=.45):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
    bs=m.node_tree.nodes['Principled BSDF'];bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
    return m
teal=mat('Mineral teal shell',(.026,.142,.14),.34,.31)
dark=mat('Graphite foam',(.035,.049,.054),.03,.78)
gun=mat('Graphite trim',(.052,.077,.083),.55,.36)
copper=mat('Brushed champagne',(.56,.32,.13),.72,.33)
steel=mat('Satin titanium',(.34,.41,.41),.78,.29)
liner=mat('Saddle lining',(.26,.119,.054),.04,.70)
cloth=mat('Acoustic textile',(.067,.086,.087),.03,.82)
ink=mat('Textile weave',(.027,.038,.04),.01,.87)
objects=[];coll={}
def surface(name,loops,material,smooth=True):
    ns=len(loops[0]);n=len(loops); verts=[tuple(Vector(p)*.001) for loop in loops for p in loop]
    faces=[tuple(reversed(range(ns)))]+[(i*ns+j,i*ns+(j+1)%ns,(i+1)*ns+(j+1)%ns,(i+1)*ns+j) for i in range(n-1) for j in range(ns)]+[tuple(range((n-1)*ns,n*ns))]
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.materials.append(material)
    bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free()
    for p in mesh.polygons:p.use_smooth=smooth and len(p.vertices)==4
    o=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(o);objects.append(o);return o
def capsule_power(v,p):return math.copysign(abs(v)**p,v)
def bandloop(x,z,dx,dz,width,thickness):
    d=math.hypot(dx,dz);nx,nz=-dz/d,dx/d
    return [(x+nx*thickness*capsule_power(cos(i*pi/12),.56),width*capsule_power(sin(i*pi/12),.56),z+nz*thickness*capsule_power(cos(i*pi/12),.56)) for i in range(24)]
def arch(name,angles,rx,rz,z0,w,h,material):
    loops=[bandloop(rx*sin(t),z0+rz*cos(t),rx*cos(t),-rz*sin(t),w,h) for t in angles];surface(name,loops,material);return loops
angs=[-1.52+3.04*i/96 for i in range(97)]
outer=arch('Continuous spring headband',angs,76,82,59,8.8,1.75,teal)
ins=arch('Crown underside lining',angs[12:85],73.5,79.1,59,7.55,1.65,liner)
for n in range(12):
    lo=n*8;hi=lo+8
    coll[f'arch_{n:02}']=[p for lp in outer[lo:hi+1:2]+ins[max(0,lo-12):max(0,hi-12)+1:2] for p in lp] if hi>=12 and lo<=84 else [p for lp in outer[lo:hi+1:2] for p in lp]
def stem(name,centers,w,h,material):
    loops=[[(x+w*capsule_power(cos(i*pi/12),.52),y+h*capsule_power(sin(i*pi/12),.52),z) for i in range(24)] for x,y,z in centers];surface(name,loops,material);return [p for lp in loops for p in lp]
def pod(name,s,profile,material):
    loops=[[(s*x,ry*cos(2*pi*i/96),rz*sin(2*pi*i/96)) for i in range(96)] for x,ry,rz in profile];surface(name,loops,material);return [p for lp in loops for p in lp]
for s,side in [(-1,'L'),(1,'R')]:
    rail=stem(side+' extension',[(s*75.9,0,65),(s*76.2,0,54),(s*77.9,0,40),(s*79.7,0,31)],1.2,4.7,steel)
    socket=stem(side+' upper ferrule',[(s*75.25,0,71),(s*75.92,0,64),(s*76.2,0,59.8)],2.1,8.95,gun)
    coll[side+'_slider']=rail+socket
    boss=stem(side+' fork socket',[(s*79.5,0,36),(s*79.9,0,32),(s*80,0,29.8)],2.1,5.4,teal)
    for t in [-1,1]:
        pts=[(s*80,t*y,z) for y,z in [(1.9,32),(5.8,30.8),(12.9,25.8),(18.8,19.5),(21.4,13),(22.3,6),(22.3,2)]]
        # A flat curved ribbon in the cup's median plane.
        loops=[]
        for j,(x,y,z) in enumerate(pts):
            p,q=pts[max(0,j-1)],pts[min(j+1,len(pts)-1)];dy=q[1]-p[1];dz=q[2]-p[2];d=math.hypot(dy,dz)
            loops.append([(x+1.15*capsule_power(cos(k*pi/10),.65),y-1.65*dz/d*capsule_power(sin(k*pi/10),.65),z+1.65*dy/d*capsule_power(sin(k*pi/10),.65)) for k in range(20)])
        surface(f'{side} fork {t}',loops,steel)
        for j in range(2):
            coll[f'{side}_fork_{t}_{j}']=[p for lp in loops[j*3:j*3+4] for p in lp]+(boss if j==0 else [])
    foam=pod(side+' low-profile pad',s,[(67,15,18),(67.15,17.7,20.4),(67.9,19.9,23),(69.5,21.1,24.1),(71.5,21.5,24.5),(73.8,21,24),(74.6,20,23)],dark)
    rim=pod(side+' seam',s,[(74.1,20.8,23.9),(74.6,21.25,24.15),(75.3,21.25,24.15),(75.65,21,23.95)],gun)
    shell=pod(side+' disc housing',s,[(75.2,20.75,23.7),(76.2,21.15,24.1),(78.7,21.1,24.05),(80.6,20.3,23.2),(81.6,18.7,21.6),(81.95,16,18.7)],teal)
    piping=pod(side+' turned rim',s,[(81.57,18.6,21.55),(81.68,18.65,21.6),(81.81,18.15,21.1)],copper)
    face=pod(side+' brushed inset',s,[(81.85,16.7,19.45),(82,16.6,19.35)],teal)
    # A closed low-poly capsule with planar opposed grip surfaces.
    cp=[(66.96,15,18),(68,20,23),(71.5,21.5,24.5),(78.7,21.1,24.05),(80.6,20.3,23.2),(82.04,16.6,19.35)]
    coll[side+'_earpiece']=[(s*x,ry*cos(k*pi/12),rz*sin(k*pi/12)) for x,ry,rz in cp for k in range(24)]
    # A nearly flush woven panel on the flat inward contact face.
    pod(side+' fabric contact face',s,[(67.05,14.45,17.4),(66.96,14.3,17.2)],cloth)
    loops=[];verts=[];faces=[]
    for k in range(-8,9):
        for l in range(-8,9):
            y=l*1.72+(k%2)*.86;z=k*1.85
            if (y/13.15)**2+(z/16)**2>1:continue
            j=len(verts);verts.extend([(s*.06695,(y+.29*cos(a*pi/3))*.001,(z+.32*sin(a*pi/3))*.001) for a in range(6)]);faces.append(tuple(range(j,j+6)))
    me=bpy.data.meshes.new('Perforation print');me.from_pydata(verts,[],faces);me.materials.append(ink);o=bpy.data.objects.new(side+' woven detail',me);bpy.context.collection.objects.link(o);objects.append(o)
    # The inset badge does not protrude beyond the housing.
    for j,length in enumerate((5.8,9.4,5.8)):
        yy=-3+j*3
        o=surface(side+f' brass index {j}',[[(s*x,yy-.42,-length/2),(s*x,yy+.42,-length/2),(s*x,yy+.42,length/2),(s*x,yy-.42,length/2)] for x in (82.005,82.04)],copper,False)
bpy.ops.object.select_all(action='DESELECT')
for o in objects:o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(OUT/'slim-on-ear.glb'),export_format='GLB',use_selection=True,export_yup=True)
folder=OUT/'collisions';folder.mkdir(exist_ok=True)
for name,points in coll.items():
    bm=bmesh.new()
    for p in points:bm.verts.new(Vector(p)*.001)
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.0000005)
    res=bmesh.ops.convex_hull(bm,input=list(bm.verts))
    hullfaces=[f for f in res['geom'] if isinstance(f,bmesh.types.BMFace)]
    verts=sorted(set(v for f in hullfaces for v in f.verts),key=lambda v:tuple(v.co));ids={v:i+1 for i,v in enumerate(verts)}
    with (folder/(name+'.obj')).open('w') as out:
        for v in verts:
            x,y,z=v.co;out.write(f'v {x:.8f} {z:.8f} {-y:.8f}\n')
        for f in hullfaces:out.write('f '+' '.join(str(ids[v]) for v in f.verts)+'\n')
    bm.free()
# Render the mesh without the colliders. Scene coordinates are meters.
sc=bpy.context.scene;sc.world=bpy.data.worlds.new('Studio');sc.world.use_nodes=True
sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.73,.80,.85,1)
sc.world.node_tree.nodes['Background'].inputs[1].default_value=.42
def aim(o,at):o.rotation_euler=(Vector(at)-o.location).to_track_quat('-Z','Y').to_euler()
def area(name,loc,power,size,col):
    light=bpy.data.lights.new(name,'AREA');light.energy=power;light.shape='DISK';light.size=size;light.color=col;o=bpy.data.objects.new(name,light);sc.collection.objects.link(o);o.location=loc;aim(o,(0,0,.062))
area('Large left softbox',(-.29,-.33,.4),5.5,.32,(1,.93,.84))
area('Right softbox',(.28,-.15,.23),4.8,.26,(.80,.94,1))
area('High strip',(.12,.20,.29),6,.20,(1,.92,.81))
sc.render.engine='CYCLES';sc.cycles.samples=24;sc.cycles.use_denoising=True
sc.render.film_transparent=True;sc.render.image_settings.color_mode='RGBA'
camdata=bpy.data.cameras.new('Studio orthographic');cam=bpy.data.objects.new('Studio orthographic',camdata);sc.collection.objects.link(cam);sc.camera=cam;camdata.type='ORTHO';camdata.clip_start=.001
for name,loc,target,scale,w,h in [('studio',(.28,-.48,.213),(0,0,.058),.217,960,960),('profile',(.076,-.40,.001),(.076,0,.001),.074,560,560)]:
    cam.location=loc;aim(cam,target);camdata.ortho_scale=scale;sc.render.resolution_x=w;sc.render.resolution_y=h;sc.render.resolution_percentage=100;sc.render.filepath=str(OUT/(name+'.png'));bpy.ops.render.render(write_still=True)
