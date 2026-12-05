"""Validate nominal FR3 source-model integration without any hardware connection."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from PIL import Image


def main(output):
    from roboeden_robot import RobotRegistry
    from robot_spheres_mcp.model import Model
    from roboeden_runtime import RobotSession
    from roboeden_simulator_bridge import PhysicsBackend,PhysicsConfig
    from robot_interface import SimulatorBridge
    from roboeden_sapien import ObjectConfig
    from roboeden_grasping.gripper import GripperGeometry
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    directory=Path(__file__).resolve().parents[1];profile=json.loads((directory/'robot_config.json').read_text())
    registry=RobotRegistry(directory.parent,robot_id='fr3_real');robot=registry.robot('fr3_real');mp=robot.motion_planning
    gripper=registry.robot('fr3_real','gripper');gm=gripper.motion_planning
    model=Model((directory/'robot.urdf').resolve());original=Model((directory/'source/original_robot.urdf').resolve())
    calibration=json.loads((directory/'cameras.json').read_text());nominal=calibration['reference_joint_positions'];q=mp.configuration(nominal)
    assert len(q)==9 and len(gm.joint_names)==2 and len(mp.coupling.full_names)==9
    assert mp.validate(q),'Nominal source reference has sphere self collision'
    asymmetric=dict(nominal);asymmetric['fr3v2_1_finger_joint2']-=.001
    physical=mp.configuration(asymmetric)
    assert physical[mp.joint_names.index('fr3v2_1_finger_joint2')]==np.float32(asymmetric['fr3v2_1_finger_joint2'])
    rng=np.random.default_rng(932135);states=rng.uniform(mp.limits[:,0],mp.limits[:,1],(33,len(q))).astype('f4')
    full=mp.expand_trajectory(states,joint_order=profile['simulator_joint_order']);assert full.shape==(33,9)
    np.testing.assert_array_equal(full,states)
    native=np.array([[[s.x,s.y,s.z,s.r] for s in mp.native.fk(row)] for row in states]);gpu=mp.fk(states)
    max_gpu=float(np.abs(native-gpu).max());assert max_gpu<2e-5
    source_states=states.copy();source_states[:,mp.joint_names.index('fr3v2_1_finger_joint2')]=source_states[:,mp.joint_names.index('fr3v2_1_finger_joint1')]
    before=[original.fk(dict(zip(mp.joint_names,row))) for row in source_states]
    after=[model.fk(dict(zip(mp.joint_names,row))) for row in source_states]
    max_original=max(float(np.abs(a[n]-b[n]).max()) for a,b in zip(before,after) for n in a);assert max_original<1e-12
    cameras=robot.camera_poses(states,T_world_root=np.eye(4));raw=json.loads((directory/'raw_camera_parameters.json').read_text())['cameras']
    source_edges=json.loads((directory/'transforms.json').read_text())['static_edges']
    camera_errors={}
    for c in calibration['cameras']:
        assert c['name'] in ('wrist','external')
        assert np.array_equal(c['intrinsics']['K'],raw[c['name']]['color']['K'])
        assert c['intrinsics']['pixel_center_offset']==0
        if c['name']=='wrist':
            mount=np.array(next(e['T_parent_child'] for e in source_edges if e['parent']=='fr3v2_1_hand_tcp' and e['child']=='wrist_color_optical'))
            expected=np.stack([ts['fr3v2_1_hand_tcp']@mount for ts in before])
        else:
            mount=np.array(next(e['T_parent_child'] for e in source_edges if e['child']=='external_color_optical'))
            expected=np.broadcast_to(mount,(len(states),4,4))
        camera_errors[c['name']]=float(np.abs(cameras[c['name']]-expected).max());assert camera_errors[c['name']]<2e-5
    geometry=GripperGeometry(gripper)
    assert geometry.open_gap>.079 and geometry.closed_gap<.001
    target=q.copy();target[mp.joint_names.index(profile['controllable_joint_order'][0])]+=.003
    assert mp.validate(target)
    goals=np.stack([target]);plans={}
    for label,locks in [('none',[]),('gripper',calibration['gripper_joint_names']),('arm_subset',[profile['controllable_joint_order'][1]])]:
        result=mp.plan_trajectory(q,goals,time_limit=1.,filtered_pointcloud=np.empty((0,3)),lock_joints=locks)
        assert result.trajectories,(label,result.statuses)
        expanded=mp.expand_trajectory(result.trajectories[0]);np.testing.assert_array_equal(expanded,result.trajectories[0])
        plans[label]={'statuses':list(result.statuses),'waypoints':len(expanded),'physical_columns':expanded.shape[1]}
    indices=[mp.joint_names.index(n) for n in mp.ik_joint_names]
    ik=mp.ik(mp.eefk(q[None]),gripper=profile['grasping']['open'],reference_joints=q,retry_configs=q[indices][None],num_retries=1,num_solutions=32)
    assert len(ik.valid_solutions)>0
    assert len(ik.valid_solutions)==int((ik.ik.converged&ik.within_limits&ik.collision_checked&ik.collision_free).sum())
    # Verify scalar/SIMD attachment policy for isolated points on each actual
    # geometric gripper link. Gripper contacts overlapping an arm sphere are not
    # exempt from arm/attachment checks.
    poses=model.fk(dict(zip(mp.joint_names,q)));Te=np.linalg.inv(mp.eefk(q[None])[0])
    records=json.loads((directory/'robot_spheres.json').read_text());arm_balls=[];contacts=[]
    for r in records:
        balls=np.array(r['spheres']);T=poses[r['link']];balls[:,:3]=balls[:,:3]@T[:3,:3].T+T[:3,3]
        if r['link'] not in robot.spec.attachment_ignored_links:arm_balls.extend(balls)
        else:contacts.append((r['link'],balls))
    arm_balls=np.array(arm_balls);tested={}
    for name,balls in contacts:
        isolated=balls[np.all(np.linalg.norm(balls[:,None,:3]-arm_balls[None,:,:3],axis=-1)>arm_balls[None,:,3]+.0002,axis=1)]
        assert len(isolated),('No isolated contact for link',name)
        center=isolated[0,:3];local=center@Te[:3,:3].T+Te[:3,3];payload={'spheres':np.array([[*local,.0001]]),'T_eef_object':np.eye(4)}
        assert mp.validate(q,attachment=payload)
        assert mp.validate(np.repeat(q[None],9,axis=0),attachment=payload).all()
        assert not mp.validate(q,spheres=np.array([[*center,.0001]]))
        tested[name]=len(isolated)
    center=arm_balls[0,:3];local=center@Te[:3,:3].T+Te[:3,3];payload={'spheres':np.array([[*local,.0001]]),'T_eef_object':np.eye(4)}
    assert not mp.validate(q,attachment=payload)
    far={'spheres':np.array([[0,0,0,.003]]),'T_eef_object':np.eye(4)};far['T_eef_object'][:3,3]=[0,0,.4]
    point=(mp.eefk(q[None])[0]@far['T_eef_object'])[:3,3]
    assert not mp.validate(q,attachment=far,spheres=np.array([[*point,.001]]))
    gripq=gm.configuration(profile['grasping']['open']);gfk=gm.fk(gripq[None])[0];GTe=np.linalg.inv(gm.eefk(gripq[None])[0]);gcenters=gfk[:,:3]@GTe[:3,:3].T+GTe[:3,3]
    attached={'spheres':np.c_[gcenters,np.full(len(gcenters),.0001)],'T_eef_object':np.eye(4)}
    assert gm.validate(gripq,attachment=attached) and gm.validate(np.repeat(gripq[None],9,axis=0),attachment=attached).all()
    assert not gm.validate(gripq,spheres=np.c_[gfk[:,:3],np.full(len(gfk),.0001)])
    carried={'spheres':np.array([[0,0,0,.002]]),'T_eef_object':np.eye(4)};carried['T_eef_object'][:3,3]=[0,0,.03]
    carried_plan=mp.plan_trajectory(q,goals,time_limit=1.,filtered_pointcloud=np.empty((0,3)),attachment=carried,query_radius_range=(min(.002,float(mp.native.min_max_radii()[0])),float(mp.native.min_max_radii()[1])),lock_joints=calibration['gripper_joint_names']);assert carried_plan.trajectories
    # Use the production shared session command/receipt path with real source
    # physics and measured observations. No inference/simulator service is used.
    def setup(scene,rng):
        T=np.eye(4);T[:3,3]=[.4,0,.025]
        scene.add_object(ObjectConfig(name='acceptance_cube',half_size=(.02,.02,.025),color=(.9,.1,.1),T_world_object=T.tolist()))
    backend=PhysicsBackend(PhysicsConfig(robot_dir=str(directory),image_width=640,image_height=360,default_scene=False,max_episode_steps=200),scene_setup=setup)
    bridge=SimulatorBridge(backend)
    try:
        observation=bridge.reset(seed=20261111);session=RobotSession(bridge,initial_observation=observation)
        from roboeden_action_tools.motion import command_trajectory
        segments=[('nominal_transit',result.trajectories[0],1.,5)]
        commands,phases=command_trajectory(robot,observation,segments,speed=.2,control_dt=bridge.robot_info.control_dt)
        receipt=session.execute_trajectory(commands);assert receipt['status']=='completed' and not receipt['command_outcome_unknown']
        observation=receipt.pop('observation');images=robot.observation_to_rgbd(observation);physical_error=float(abs(np.diff(observation.robot_state.gripper_joint_positions)[0]))
        assert np.isfinite(physical_error)
        robot.capture_context(observation)  # Keep both measured finger coordinates, including any difference.
        scaled_K={}
        for frame in observation.images:
            c=next(c for c in calibration['cameras'] if c['name']==frame.name);K=np.array(c['intrinsics']['K']);K[0]*=frame.rgb.shape[1]/c['intrinsics']['width'];K[1]*=frame.rgb.shape[0]/c['intrinsics']['height']
            assert np.allclose(frame.extras['K'],K,atol=1e-4) and frame.extras['pixel_center_offset']==0
            scaled_K[frame.name]=float(np.abs(frame.extras['K']-K).max());Image.fromarray(frame.rgb).save(output/(frame.name+'.png'))
        np.savez_compressed(output/'native-and-gpu-fk.npz',states=states,physical_states=full,native=native,gpu=gpu)
        sensor={}
        for frame,observed_frame in zip(images,observation.images):
            for key,value in [('rgb',frame.rgb),('depth',frame.depth),('K',frame.K),('T_world_camera',frame.T_world_camera)]:sensor[observed_frame.name+'_'+key]=value
        sensor.update(T_world_root=observation.robot_base_pose_world,T_world_gripper=robot.gripper_root_poses()[0],observed_fingers=observation.robot_state.gripper_joint_positions)
        np.savez_compressed(output/'observation.npz',**sensor)
        report={'schema_version':1,'robot_id':'fr3_real','hardware_contacted':False,'scope':'Nominal source-model simulation/planning acceptance only','kernel_dimensions':{'robot':len(q),'gripper':len(gm.joint_names),'physical':len(mp.coupling.full_names)},'cameras_sha256':hashlib.sha256((directory/'cameras.json').read_bytes()).hexdigest(),'fresh_states':len(states),'max_gpu_native_sphere_difference_m':max_gpu,'max_original_link_transform_difference':max_original,'camera_pose_errors':camera_errors,'gripper_aperture_m':{'open':geometry.open_gap,'closed':geometry.closed_gap},'plans':plans,'ik_valid_returned':len(ik.valid_solutions),'all_fewer_than_requested_returned':True,'attachment_isolated_contacts':tested,'carried_plan_statuses':list(carried_plan.statuses),'runtime_receipt':receipt,'simulation_finger_difference_m':physical_error,'asymmetric_observation_accepted':True,'camera_intrinsic_errors':scaled_K,'limitations':profile['runtime_integration']['approved_scope_exclusions']}
        (output/'runtime_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:bridge.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);main(parser.parse_args().output)
