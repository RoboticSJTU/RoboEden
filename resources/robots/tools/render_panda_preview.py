"""Reproduce the fixed Panda material views with native SAPIEN physics scene.

Usage: python robot_configs/tools/render_panda_preview.py OUTPUT_DIRECTORY
No physics steps, model inference, compilation or source modifications.
"""
from pathlib import Path
import json,sys,time
import numpy as np
from PIL import Image
from roboeden_sapien import Scene,SceneConfig,ArticulationConfig,CameraConfig

out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[2]
started=time.perf_counter()
q=dict(zip(['robot0_joint'+str(i) for i in range(1,8)], [0,-.35,0,-2.2,0,1.85,.8]))
q.update(gripper0_finger_joint1=.035,gripper0_finger_joint2=-.035)
arrays={}
with Scene(SceneConfig(ground=True)) as scene:
 scene.load_articulation(ArticulationConfig(name='robot',urdf_path=str(root/'robot_configs/libero_panda/robot.urdf'),initial_joints=q))
 for name,eye in [('front',(1.25,-1.35,1.0)),('side',(-1.2,-1.3,.95))]:
  z=np.array((0,0,.48))-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x);y=np.cross(z,x)
  pose=np.eye(4);pose[:3,:3]=np.column_stack((x,y,z));pose[:3,3]=eye
  scene.add_camera(CameraConfig(name=name,width=640,height=480,K=[[510,0,320],[0,510,240],[0,0,1]],T_parent_camera=pose.tolist()))
 for name,frame in scene.capture_observation().items():
  arrays[name+'_rgb']=frame.rgb;arrays[name+'_depth']=frame.depth
  Image.fromarray(frame.rgb).save(out/(name+'.png'))
 assert scene.get_scene_state()['step_index']==0
 info={'renderer':'sapien','physics_system':type(scene.native.get_physx_system()).__name__}
np.savez_compressed(out/'frames.npz',**arrays)
(out/'render.json').write_text(json.dumps({'wall_seconds':time.perf_counter()-started,'renderer':info,'physics_steps':0,'joint_positions':q},indent=2,default=str)+'\n')
print('rendered',list(arrays),'seconds',time.perf_counter()-started)
