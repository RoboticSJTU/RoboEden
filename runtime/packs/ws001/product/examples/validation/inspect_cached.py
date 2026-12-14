"""Persist public RGB-D and calibrated camera transforms for finite diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from roboeden_runtime.observation import RobotSessionClient
from agent_generated.video_validation.recording import Recording

p=argparse.ArgumentParser()
p.add_argument('output',type=Path)
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
info=json.load(open('session.json'))
obs=RobotSessionClient(Path(info['ipc_directory'])/'bridge.sock',info['bridge_token']).get_observation()
robot=Recording('scene-models/current').robot()
context=robot.capture_context(obs,observation_id=obs.extras['observation_id'])
data=dict(T_root_eef=context.T_root_eef,T_world_root=context.T_world_root)
for name,im in context.images.items():
    Image.fromarray(im.rgb).save(args.output/(name+'.png'))
    data.update({name+'_depth':im.depth,name+'_K':im.K,name+'_T_world_camera':im.T_world_camera})
np.savez_compressed(args.output/'rgbd.npz',**data)
(args.output/'observation.txt').write_text(obs.extras['observation_id'])
