"""Legacy furniture fixture builder, not the generic host. Never import in capture policy."""
import json,copy,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from roboeden_sapien import SceneDefinition,ObjectConfig,ArticulationConfig
REPO=Path(__file__).resolve().parents[2]
DEFAULT=Path(__file__).resolve().parents[1]/'config/scene.json'
def transform(p,yaw=0):
 T=np.eye(4);T[:3,3]=p;T[:3,:3]=Rotation.from_euler('z',yaw).as_matrix();return T.tolist()
def cabinet_asset(root):
 folder=root/'furnitures/oak_handle_cabinet';folder.mkdir(parents=True,exist_ok=True)
 robot=ET.Element('robot',name='oak_handle_cabinet')
 def link(name,boxes,mass):
  l=ET.SubElement(robot,'link',name=name);inertial=ET.SubElement(l,'inertial');ET.SubElement(inertial,'origin',xyz='0 0 .14');ET.SubElement(inertial,'mass',value=str(mass));ET.SubElement(inertial,'inertia',ixx='.02',iyy='.02',izz='.02',ixy='0',ixz='0',iyz='0')
  for xyz,size,color in boxes:
   for tag in ['visual','collision']:
    node=ET.SubElement(l,tag);ET.SubElement(node,'origin',xyz=' '.join(map(str,xyz)));ET.SubElement(ET.SubElement(node,'geometry'),'box',size=' '.join(map(str,size)))
    if tag=='visual':ET.SubElement(ET.SubElement(node,'material',name=''), 'color',rgba=' '.join(map(str,[*color,1])))
 oak=(.52,.30,.12);door=(.72,.47,.22);gold=(.95,.66,.10)
 link('case',[([.102,0,.14],[.016,.22,.28],oak),([0,-.102,.14],[.20,.016,.28],oak),([0,.102,.14],[.20,.016,.28],oak),([0,0,.008],[.20,.188,.016],oak),([0,0,.272],[.20,.188,.016],oak),([0,0,.14],[.20,.188,.012],oak)],2)
 # Hinge at front left; positive Z rotation opens toward the robot (-X).
 link('door',[([0,.104,0],[.014,.204,.252],door),([-.028,.172,0],[.014,.014,.12],gold),([-.014,.172,-.05],[.028,.014,.014],gold),([-.014,.172,.05],[.028,.014,.014],gold)],.25)
 j=ET.SubElement(robot,'joint',name='door_hinge',type='revolute');ET.SubElement(j,'parent',link='case');ET.SubElement(j,'child',link='door');ET.SubElement(j,'origin',xyz='-.11 -.104 .14');ET.SubElement(j,'axis',xyz='0 0 1');ET.SubElement(j,'limit',lower='0',upper='1.5707963267948966',effort='15',velocity='1');ET.SubElement(j,'dynamics',damping='.3',friction='.02')
 ET.indent(robot);ET.ElementTree(robot).write(folder/'model.urdf',encoding='utf-8',xml_declaration=True)
 (folder/'source.json').write_text(json.dumps({'source':'Procedural asset authored in RoboEden','generator':'simulation_human/functions/build_scene.py:cabinet_asset','units':'metres','dimensions_m':[.22,.22,.28],'joint':'door_hinge 0..pi/2 rad, opens toward -X','preview':'preview_closed.jpg'},indent=2)+'\n')
 (folder/'README.md').write_text('# Desktop Cabinet with Prominent Vertical Handle\n\nOriginal parametric test asset, 0.22 × 0.22 × 0.28 m, oak-colored cabinet and gold vertical handle. Entry point model.urdf; Z up, front -X, positive door_hinge rotation opens outward 90°. Box collisions match visual geometry.\n\n![SAPIEN preview](preview_closed.jpg)\n\nGenerator: repository simulation_human/functions/build_scene.py. May be used and modified within this project; not a third-party scanned asset.\n')
 return folder/'model.urdf'
def scaled_urdf(source,scale,output):
 tree=ET.parse(source)
 for origin in tree.iter('origin'):
  if origin.get('xyz'):origin.set('xyz',' '.join(str(float(x)*scale) for x in origin.get('xyz').split()))
 for mesh in tree.iter('mesh'):
  mesh.set('filename',str((source.parent/mesh.get('filename')).resolve()));mesh.set('scale',' '.join(str(float(x)*scale) for x in mesh.get('scale','1 1 1').split()))
 for box in tree.iter('box'):box.set('size',' '.join(str(float(x)*scale) for x in box.get('size').split()))
 for mass in tree.iter('mass'):mass.set('value',str(float(mass.get('value'))*scale**3))
 for inertia in tree.iter('inertia'):
  for k,v in list(inertia.attrib.items()):inertia.set(k,str(float(v)*scale**5))
 for joint in tree.iter('joint'):
  if joint.get('type')=='prismatic':
   for k in ['lower','upper','velocity']:
    limit=joint.find('limit')
    if limit.get(k):limit.set(k,str(float(limit.get(k))*scale))
 tree.write(output,encoding='utf-8',xml_declaration=True);return output

def build(config_path=DEFAULT,output=None):
 cfg=json.loads(Path(config_path).read_text())
 from roboeden_robot import load_selection
 cfg['robot_id']=load_selection(Path(config_path).resolve().parent/cfg['robot_selection']).robot_id
 out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True)
 root=REPO/cfg['asset_root'];layout=cfg['layout'];table=layout['table']
 objects=[ObjectConfig(name='table',body_type='static',half_size=table['half_size'],T_world_object=transform(table['position_m']),color=(.45,.38,.3))]
 for n,a in [('apple','apple_small_ycb_013'),('bowl','turquoise_bowl_small_gso'),('mouse','white_wireless_mouse_scan_derived')]:
  folder=root/'objects'/a;m=json.loads((folder/'manifest.json').read_text());e=layout[n]
  objects.append(ObjectConfig(name=n,shape='mesh',visual_mesh=str(folder/'model.glb'),collision_meshes=[str(folder/v) for v in m['collision_meshes']],scale=(e['scale'],)*3,T_world_object=transform(e['position_m'],e['yaw_rad'])))
 arts=[]
 for n,source in [('drawers',root/'furnitures/desktop_drawer_reconstructed_video/model.urdf'),('cabinet',root/'furnitures/oak_handle_cabinet/model.urdf')]:
  e=layout[n];source=scaled_urdf(source,e['scale'],out/'drawers_scaled.urdf') if 'scale' in e else source
  joints={j.get('name'):0 for j in ET.parse(source).getroot().findall('joint') if j.get('type')!='fixed'}
  arts.append(ArticulationConfig(name=n,urdf_path=str(source),T_world_root=transform(e['position_m'],e['yaw_rad']),initial_joints=joints,stiffness=350,damping=12))
 camera=json.loads((REPO/cfg['camera_config']).read_text());camera['reference_joint_positions']=cfg['initial_joint_positions']
 # This file contains calibration/robot configuration only; it can be shared with capture.
 profile=out/'robot_cameras.json'
 profile.write_text(json.dumps(camera,indent=2)+'\n')
 return SceneDefinition(objects=objects,articulations=arts),cfg,profile


def create_scene(config_path, output):
    """Explicit generic-host adapter for this retained furniture fixture."""
    return build(config_path, output)[0]
