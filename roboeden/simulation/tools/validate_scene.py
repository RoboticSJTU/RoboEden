"""Legacy furniture fixture validation only; not a generic host or current-scene selector."""
import json,sys,subprocess,shutil
from pathlib import Path
import numpy as np,cv2
from build_scene import build,REPO,DEFAULT
from demo_driver import DemoDriver
from roboeden_simulator_bridge import PhysicsConfig,PhysicsBackend,SimulatorBridge
from robot_interface import JointPositionCommand
from roboeden_robot import RobotRegistry

def main():
 out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=True)
 definition,cfg,camera=build(DEFAULT,out/'host')
 robot_copy=out/'robots'/cfg['robot_id'];shutil.copytree(REPO/'runtime/resources/robots'/cfg['robot_id'],robot_copy)
 (robot_copy/'capture_cameras.json').write_bytes(camera.read_bytes())
 backend=PhysicsBackend(PhysicsConfig(robot_dir=str(robot_copy),camera_config='capture_cameras.json',default_scene=False,max_episode_steps=None),scene_definition=definition)
 checks={};visible=[]
 with SimulatorBridge(backend) as bridge:
  obs=bridge.reset(seed=23);scene=backend.scene
  for f in obs.images:cv2.imwrite(str(out/f'initial_{f.name}.jpg'),cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR))
  frame=scene.capture_observation(['wrist'],include_segmentation=True)['wrist'];image=frame.rgb.copy()
  for name in ['drawers','cabinet','apple','bowl','mouse']:
   ids=[x.entity.per_scene_id for x in scene._robots[name]['robot'].get_links()] if name in scene._robots else [scene._actors[name].per_scene_id]
   mask=np.isin(frame.segmentation,ids);yy,xx=np.where(mask);assert len(xx)>100
   box=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1];assert min(box[:2])>10 and box[2]<1910 and box[3]<1070
   cv2.rectangle(image,tuple(box[:2]),tuple(box[2:]),(255,190,0),2);cv2.putText(image,name,(box[0],box[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,100,0),2)
   visible.append(dict(name=name,visible_pixels=len(xx),bbox_xyxy=box))
  cv2.imwrite(str(out/'setup_visibility.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
  command=JointPositionCommand(np.r_[obs.robot_state.joint_positions,obs.robot_state.gripper_position])
  driver=DemoDriver(backend,cfg['demonstration']);videos={n:subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate','20','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(n+'.mp4'))],stdin=subprocess.PIPE) for n in [entry['name'] for entry in backend._data['cameras']]}
  segments=[];i=0;contacts=[];opened={}
  try:
   for name in ['drawers','cabinet']:
    reply=driver.request({'request_id':name+'-validation','revision':0,'object_id':name,'camera_ready':True,'joint_names':[j.name for j in scene._robots[name]['robot'].get_active_joints()]});assert reply['status']=='accepted',reply
    start=i;maximum=np.zeros_like(scene._robots[name]['robot'].get_qpos())
    for _ in range(800):
     driver.before_step(command.positions);result=bridge.step(command);driver.after_step()
     q=scene._robots[name]['robot'].get_qpos();maximum=np.maximum(maximum,q)
     for frame in result.observation.images:videos[frame.name].stdin.write(frame.rgb.tobytes())
     if name=='cabinet' and q[0]>1.54 and 'cabinet' not in opened:
      f=next(f for f in result.observation.images if f.name=='wrist');cv2.imwrite(str(out/'cabinet_open.jpg'),cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR));opened[name]=True
     for c in scene.native.get_contacts():
      if any(p.separation<-.002 for p in c.points):contacts.append([b.entity.name for b in c.bodies])
     i+=1;status=driver.status()
     if status['status']=='complete':break
     if status['status'] in ['failed','needs_retreat']:raise RuntimeError(status)
    else:raise RuntimeError('No demo completion')
    limits=scene._robots[name]['robot'].get_qlimits()[:,1];assert np.all(maximum>=limits-.004),(maximum,limits)
    segments.append(dict(name=name,start_s=start/20,end_s=i/20,maximum_joint_positions=maximum.tolist(),final_joint_positions=q.tolist(),completion=status))
  finally:
   for v in videos.values():v.stdin.close();assert v.wait()==0
  result=dict(visibility_setup_only=visible,sweeps=checks,physical_demonstrations=segments,penetrating_contact_pairs=sorted(set(map(tuple,contacts))),scope='Setup agent uses native scene for validation; capture policy must not read setup visibility, geometry or native joint data.')
  (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
  folder=REPO/'roboeden/simulation/assets/furnitures/oak_handle_cabinet';(folder/'preview_closed.jpg').write_bytes((out/'initial_wrist.jpg').read_bytes());(folder/'preview_open.jpg').write_bytes((out/'cabinet_open.jpg').read_bytes())
  print(json.dumps(result,indent=2))
if __name__=='__main__':main()
