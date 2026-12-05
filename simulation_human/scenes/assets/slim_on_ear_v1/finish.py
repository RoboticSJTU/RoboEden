"""Validate exported geometry and assemble the dimensioned preview from studio renders."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import trimesh,numpy as np,json,subprocess,zipfile
p=Path(__file__).resolve().parent
scene=trimesh.load_scene(p/'slim-on-ear.glb');assert np.isfinite(scene.bounds).all()
files=sorted((p/'collisions').glob('*.obj'));assert len(files)==24
for path in files:
    h=trimesh.load_mesh(path).convex_hull
    path.write_text(trimesh.exchange.obj.export_obj(h,digits=12,include_normals=False,include_color=False,include_texture=False))
    mesh=trimesh.load_mesh(path)
    assert mesh.is_watertight and mesh.is_convex and mesh.volume>0 and len(mesh.vertices)<255,path
pad=trimesh.load_mesh(p/'collisions/L_earpiece.obj').extents*1000
assert 15<pad[0]<15.2
spec={'status':'Default headphones in the complex workstation preset.','units':'metres','frame':'Right handed, Y up toward crown, X across cups.','visual_mesh':'slim-on-ear.glb','collision_meshes':[str(f.relative_to(p)) for f in files],'overall_visual_xyz_mm':np.round(scene.extents*1000,2).tolist(),'earpiece_collider_xyz_mm':np.round(pad,2).tolist()}
(p/'spec.json').write_text(json.dumps(spec,indent=2)+'\n')
W,H=1450,895
im=Image.new('RGB',(W,H),'#f8f7f3');d=ImageDraw.Draw(im)
def font(name,pt):return ImageFont.truetype(subprocess.check_output(['fc-match','-f','%{file}',name],text=True),pt)
def label(x,y,t,pt=18,c='#283e3d',name='DejaVu Sans'):d.text((x,y),t,font=font(name,pt),fill=c)
def pic(name,box):
    src=Image.open(p/name).convert('RGBA');w,h=box[2:];src=src.resize((w,h),Image.LANCZOS);im.paste(src,box[:2],src)
label(58,28,'R O B O E D E N     /     W S 0 0 1',17,'#31756c','DejaVu Sans:style=Bold')
label(57,57,'Slim On-Ear',62,'#133c38','DejaVu Sans:style=Bold')
label(1065,95,'HEADPHONE STUDY     /     01',19,'#687575')
d.line((57,153,1393,153),fill='#b6c3bb',width=2)
d.rounded_rectangle((57,183,856,790),16,fill='#e6ebe5')
d.rounded_rectangle((881,183,1393,790),16,fill='#eeece3')
label(83,202,'01   /   ASSEMBLY',16,'#47756e','DejaVu Sans:style=Bold')
label(908,202,'02   /   EARPIECE PROFILE',16,'#47756e','DejaVu Sans:style=Bold')
pic('studio.png',(138,182,627,627))
# Use the known orthographic scale to align witness lines to the pad and shell.
x0,y0,side=912,260,451
pic('profile.png',(x0,y0,side,side))
x1=round(x0+side*(.5+(66.96-76)/74));x2=round(x0+side*(.5+(82.04-76)/74))
yb=694
for x in [x1,x2]:
    d.line((x,657,x,yb+8),fill='#4f766b',width=1)
d.line((x1,yb,x2,yb),fill='#355d54',width=2)
for x,sg in [(x1,1),(x2,-1)]:d.polygon([(x,yb),(x+7*sg,yb-3),(x+7*sg,yb+3)],fill='#355d54')
msg='15.1 mm';f=font('DejaVu Sans:style=Bold',30);width=d.textlength(msg,font=f);d.text(((x1+x2-width)/2,yb+9),msg,font=f,fill='#214943')
label(908,750,'Pad face to outer shell',19,'#576963')
d.line((57,817,1393,817),fill='#b6c3bb',width=2)
label(58,838,'DIMENSIONS',16,'#41786b','DejaVu Sans:style=Bold')
label(220,834,'Earpiece  49 × 43 mm',21)
label(652,834,'Overall  164 × 167 mm',21)
label(1123,834,'Workstation preset',20,'#536a60')
im.save(p/'preview.png',optimize=True)
with zipfile.ZipFile(p/'slim-on-ear-assets.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in [p/'slim-on-ear.glb',p/'spec.json',p/'preview.png',*files]:z.write(f,f.relative_to(p))
print(json.dumps(spec,indent=2))
