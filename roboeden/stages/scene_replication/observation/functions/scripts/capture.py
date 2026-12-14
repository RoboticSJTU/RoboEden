"""Observation-only acquisition policy; no simulator/native/asset imports."""
import os
import signal
import re
import uuid
from contextlib import contextmanager
import json, math, time, tomllib
from pathlib import Path
import numpy as np
import cv2
from roboeden_robot import RobotRegistry
from roboeden_runtime.demo_dialogue import spoken_turn, subject, prompt
from roboeden_runtime.paths import repository_root
from roboeden_runtime.capture_transport import CaptureSessionClient
from roboeden_pointcloud import RGBDImage,voxelize,to_pointcloud
from .recording import FrameJournal, save_json, recover, export_videos, read_frames
from .segments import segment_purposes
from .shots import box_pose, track_targets, select_clips, ik_seeds
from .clarification import pending as pending_clarification, remaining_wait
from .delivery import work_directory, export_delivery, clean_work_media, capture_robot_selection

REPO=repository_root()
OUT=REPO/'runs/capture'
DEFAULT_CONFIG=REPO/'roboeden/stages/scene_replication/observation/config/capture.json'
CFG=json.loads(DEFAULT_CONFIG.read_text())
SPECS={}
DELIVERY=None

WRIST=CFG['camera_name']

save = save_json

class CaptureInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(signal.Signals(signum).name)

@contextmanager
def stop_signals():
    previous = {}
    def stop(signum, frame):
        # Let evidence finalization finish even if another stop arrives.
        for number in previous:
            signal.signal(number, signal.SIG_IGN)
        raise CaptureInterrupted(signum)
    try:
        for number in (signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.signal(number, stop)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)

def native_box(shape,box):
    values=np.asarray(box,float)
    h,w=shape
    if (values.shape!=(4,) or not np.isfinite(values).all() or
            not np.equal(values,np.floor(values)).all()):
        raise ValueError('bbox_xyxy must contain four integer pixel coordinates')
    x0,y0,x1,y1=values.astype(int)
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):
        raise ValueError('bbox_xyxy must lie inside the initial image')
    return [int(x0),int(y0),int(x1),int(y1)]


def localize_box(frame, box, *, depth_limit):
    x0,y0,x1,y1=native_box(frame.depth.shape,box)
    depth=frame.depth[y0:y1,x0:x1]
    valid=depth[np.isfinite(depth)&(depth>0)&(depth<depth_limit)]
    if not len(valid):raise ValueError('No measured depth in annotated target; choose a visible box')
    z=float(np.median(valid))
    offset=frame.pixel_center_offset
    pixels=np.array([[x0+offset,y0+offset,1],[x1-1+offset,y0+offset,1],
                     [x0+offset,y1-1+offset,1],[x1-1+offset,y1-1+offset,1]])
    camera=(pixels@np.linalg.inv(frame.K).T)*z
    world=camera@frame.T_world_camera[:3,:3].T+frame.T_world_camera[:3,3]
    return dict(bbox_xyxy=[int(x0),int(y0),int(x1),int(y1)],
                center=world.mean(axis=0),bounds=np.array([world.min(axis=0),world.max(axis=0)]))

class Capture:
    def __init__(self,bridge):
        if CFG.get('depth_stride',1)!=1:raise ValueError('Capture requires depth_stride=1; regenerate the public capture configuration')
        self.bridge=bridge;self.obs,self.info=bridge.get_observation()
        selected=capture_robot_selection(CFG)
        self.robot=RobotRegistry(selected.robot_configs,robot_id=selected.robot_id).robot(selected.robot_id,camera_config=selected.camera_config)
        self.mp=self.robot.motion_planning
        self.arm_count=len(self.info.joint_names)
        if tuple(self.info.joint_names)!=tuple(self.mp.ik_joint_names):raise ValueError("Backend arm order must match configured IK order")
        self.bridge.on_step=self._received
        settings=tomllib.loads((REPO/'runtime/libraries/config.toml').read_text())['motion_planning']
        self.speed=settings['execution']['joint_speed_rad_s'];self.spacing=settings['tracking']['cartesian_spacing_m']
        self.dt=self.info.control_dt;self.fps=round(1/self.dt)
        self.context=self.robot.capture_context(self.obs)
        self.last_command=np.r_[self.obs.robot_state.joint_positions,self.obs.robot_state.gripper_position]
        self.initial_joints=self.context.configuration.configuration.copy()
        self.mount=np.linalg.inv(self.context.T_root_eef)@np.linalg.inv(self.context.T_world_root)@self.context.images[WRIST].T_world_camera
        self.track_segments=set()
        self._recording_enabled=True
        self.frames=[];self.receipts=[];self.selections=[];self._finished=False;self.segments=[];self.events=[];self.calls=[];self.pcd=None;self.objects={}
        for d in ['depth','evidence','planning']:(OUT/d).mkdir(parents=True,exist_ok=True)
        from roboeden_robot.config import sha256
        # Preserve the acquisition-time identity; export must not silently select
        # a newer camera file, robot definition or joint order during finalization.
        setup = dict(robot_id=selected.robot_id, camera_config=selected.camera_config,
                     camera_sha256=sha256(selected.robot_dir / selected.camera_config),
                     profile_sha256=self.robot.spec.hashes['profile'],
                     urdf_sha256=self.robot.spec.hashes['source_urdf'], joint_order=list(self.robot.joint_names))
        self.journal=FrameJournal(OUT,wrist=WRIST,fps=self.fps,capture_setup=setup)
        # Robot camera loading already rejects distorted/non-pinhole inputs.
        save(OUT/'calibration.json',dict(camera_name=WRIST,width=self.context.images[WRIST].rgb.shape[1],height=self.context.images[WRIST].rgb.shape[0],K=self.context.images[WRIST].K,pixel_center_offset=self.context.images[WRIST].pixel_center_offset,axes='OpenCV right/down/forward',depth='optical Z metres',distortion=[0.]*5,world='Recording world; T_world_root maps the robot base into this frame',extrinsics='Per-frame FK from measured joints; T_world_camera in frames.jsonl',fps=self.fps))
        save(OUT/'camera_calibrations.json',{n:dict(K=f.K,width=f.rgb.shape[1],height=f.rgb.shape[0],pixel_center_offset=f.pixel_center_offset,axes='OpenCV right/down/forward',depth='optical Z metres',distortion=[0.]*5) for n,f in self.context.images.items()})
        self.record()
    def event(self,kind,**values):
        row=dict(kind=kind,frame=len(self.frames)-1,time_s=self.obs.sim_time,**values);self.events.append(row);save(OUT/'events.json',self.events);print(json.dumps(row,ensure_ascii=False,default=str),flush=True)
    def record(self):
        row=dict(robot_base_link=self.obs.robot_base_link,time_s=self.obs.sim_time,step_index=self.obs.step_index,joints=self.context.joints.copy(),T_world_root=self.context.T_world_root.copy(),T_world_camera={n:f.T_world_camera.copy() for n,f in self.context.images.items()},command=self.last_command.copy())
        # The host receives its next-frame ACK only after images, depth and measured
        # metadata are committed. A journal survives signals and hard termination.
        self.frames.append(self.journal.append(row,self.context.images))
    def _received(self,observation):
        self.obs=observation
        self.last_command=self._commands[self._command_index]
        self._command_index+=1
        self.context=self.robot.capture_context(self.obs,observation_id=f'step-{self.obs.step_index}',reference_joints=self.initial_joints)
        self._tracking_error=max(self._tracking_error,float(np.max(np.abs(self.context.joints[:self.arm_count]-self.last_command[:self.arm_count]))))
        if self._recording_enabled:self.record()
    def _execute_commands(self,commands):
        self._commands=np.asarray(commands,float);self._command_index=0;self._tracking_error=0.
        receipt=dict(status='submitted_unknown',command_outcome_unknown=True,total_steps=len(self._commands),start_frame=len(self.frames),expected_step=self.obs.step_index,recorded=getattr(self,'_recording_enabled',True))
        self.receipts.append(receipt);save(OUT/'trajectory_receipts.json',self.receipts)
        result=self.bridge.execute_trajectory(self._commands)
        receipt.update({k:v for k,v in result.items() if k!='observation'})
        receipt['end_frame_exclusive']=len(self.frames)
        save(OUT/'trajectory_receipts.json',self.receipts)
        if result['status']!='completed' or result['truncated'] or result['recording_errors'] or result.get('command_outcome_unknown'):
            raise RuntimeError('Partial/unknown execution; preserve evidence and re-observe, never replay: '+str({k:v for k,v in result.items() if k!='observation'}))
        return self._tracking_error
    def step(self,q=None):
        # A stationary simulator sample is an explicit one-command hold trajectory.
        command=self.last_command if q is None else np.r_[q[:self.arm_count],self.last_command[-1]]
        self._execute_commands([command])
    def mark(self,name,kind,start,**extra):
        self.segments.append(dict(name=name,kind=kind,start_frame=start,end_frame_exclusive=len(self.frames),start_s=start/self.fps,end_s=len(self.frames)/self.fps,**extra));save(OUT/'segments.json',dict(fps=self.fps,ranges='start inclusive, end exclusive',segments=self.segments))
        cv2.imwrite(str(OUT/'evidence'/f'{name}_end.jpg'),cv2.cvtColor(self.context.images[WRIST].rgb,cv2.COLOR_RGB2BGR))
    def environment(self):
        if getattr(self,'_environment_step',None)==self.obs.step_index:return
        # Restrict raw depth before voxelization, then retain a robot-centred workspace.
        # This uses only measured depth and the observed robot base; no scene geometry.
        images=[]
        for frame in self.context.images.values():
            depth=np.where((frame.depth>0)&(frame.depth<CFG['depth_limit_m']),frame.depth,0).astype(np.float32)
            images.append(RGBDImage(frame.rgb,depth,frame.K,frame.T_world_camera,frame.pixel_center_offset))
        raw=to_pointcloud(voxelize(images),T_target_world=np.linalg.inv(self.context.T_world_root))
        raw=raw[np.linalg.norm(raw,axis=1)<CFG['workspace_radius_m']]
        p=self.mp.filter_self_from_pointcloud(raw,self.context.joints)
        self.event('local_observed_points',raw_points=len(raw),filtered_points=len(p),workspace_radius_m=CFG['workspace_radius_m'])
        # Retain all previously observed static occupied voxels; no deletion of hidden obstacles.
        self.pcd=p.copy() if self.pcd is None else np.vstack([self.pcd,p])
        _,unique=np.unique(np.round(self.pcd,5),axis=0,return_index=True);self.pcd=self.pcd[np.sort(unique)]
        self.planning_context=self.mp.prepare_context(pointcloud=self.pcd,config_path=REPO/'runtime/libraries/config.toml')
        self.event('observed_environment',points=len(self.pcd),start_valid=bool(self.mp.validate(self.context.configuration.configuration,context=self.planning_context)))
        self._environment_step=self.obs.step_index
    def to_eef(self,poses):return np.linalg.inv(self.context.T_world_root)@poses@np.linalg.inv(self.mount)
    def log_call(self,name,**row):
        self.calls.append(dict(method=name,**row));save(OUT/'planning/calls.json',self.calls)
    def execute(self,path,name,kind):
        start=len(self.frames);q=self.context.configuration.configuration
        save(OUT/'active_segment.json',dict(name=name,kind=kind,start_frame=start))
        # Native geometry was collision checked; only time interpolation occurs here.
        if not self.mp.validate_observed_motion(self.context.joints,path[0],context=self.planning_context):raise RuntimeError('Observed-to-path start invalid')
        targets=np.vstack([q,np.array(path)])
        commands=[]
        for a,b in zip(targets[:-1],targets[1:]):
            steps=max(1,int(math.ceil(np.max(np.abs(b[:self.arm_count]-a[:self.arm_count]))/(self.speed*self.dt))))
            for i in range(1,steps+1):
                command=a+(b-a)*(i/steps)
                commands.append(np.r_[command[:self.arm_count],self.last_command[-1]])
        # Transits update live state but never append sensor frames or review clips.
        previous=getattr(self,'_recording_enabled',True)
        self._recording_enabled=kind!='transition'
        try:
            max_error=self._execute_commands(commands)
        finally:
            self._recording_enabled=previous
        if kind!='transition':self.mark(name,kind,start,max_tracking_error_rad=max_error)
        (OUT/'active_segment.json').unlink(missing_ok=True)
        self.event('executed',name=name,frames=len(self.frames)-start,max_tracking_error_rad=max_error)
        # Refresh the observed collision world on the next move, not on the recording path.
    def finish(self,status,error=None):
        if self._finished:return
        result=recover(OUT,status=status,error=error)
        result.update(joint_speed_rad_s=self.speed,cartesian_spacing_m=self.spacing)
        save(OUT/'result.json',result)
        self._finished=True
        try:
            if DELIVERY is None:
                export_videos(OUT,read_frames(OUT),dict(wrist=WRIST,fps=self.fps))
            elif self.selections:
                delivered=export_delivery(OUT,DELIVERY,self.selections,
                    status=status if status in ('complete','inventory_only') else 'incomplete',error=error,robot_config=CFG,
                    model_frames=getattr(self,'model_frames',None))
                delivered.update(joint_speed_rad_s=self.speed,cartesian_spacing_m=self.spacing)
                save(DELIVERY/'result.json',delivered)
            else:
                save(DELIVERY/'result.json',dict(status='incomplete',error=error,frames=0,
                    committed_work_frames=len(read_frames(OUT)),working_directory=str(OUT),
                    reconstruction_ready=False,reason='No visually approved segment; work evidence is not a delivery'))
        except BaseException as failure:
            target=DELIVERY if DELIVERY is not None else OUT
            result.update(status='incomplete',error='Delivery export interrupted or failed: '+str(failure))
            save(target/'result.json',result)
            raise
        finally:
            self.journal.close()
        if DELIVERY is not None and self.selections and status in ('complete','inventory_only'):
            try:
                clean_work_media(OUT)
            except OSError as failure:
                # A maintenance failure must not invalidate a verified dense delivery.
                delivered['cleanup_warning']=str(failure)
                save(DELIVERY/'result.json',delivered)
    def inventory(self):
        image=self.context.images[WRIST].rgb.copy()
        self.objects={name:dict(bbox_xyxy=native_box(image.shape[:2],spec['bbox_xyxy']))
                      for name,spec in SPECS.items()}
        rows=[]
        for name,o in self.objects.items():
            box=o['bbox_xyxy']
            rows.append(dict(object_id=name,name=SPECS[name]['name'],bbox_xyxy=box))
            cv2.rectangle(image,tuple(box[:2]),tuple(box[2:]),(255,190,0),2)
            cv2.putText(image,name,(box[0],max(16,box[1]-8)),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,100,0),2)
        save(OUT/'initial_objects.json',dict(schema_version=1,frame_id=0,timestamp_s=self.frames[0]['time_s'],video_time_s=0.,camera=WRIST,width=image.shape[1],height=image.shape[0],bbox_convention='xyxy pixels, top-left, right/bottom exclusive',source='Agent annotations on initial public RGB',objects=rows))
        cv2.imwrite(str(OUT/'initial_objects.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT/'initial_rgb.jpg'),cv2.cvtColor(self.context.images[WRIST].rgb,cv2.COLOR_RGB2BGR))
        save(OUT/'objects.json',self.objects)
    def interpreted_reply(self, key):
        # Real people speak freely; the agent interprets replies not authored by the simulator.
        path=OUT/'capture_control/interpreted_reply.json'
        if path.exists():
            reply=json.loads(path.read_text())
            if (reply.get('request_id'), reply.get('revision')) == (key['request_id'],key['revision']):
                if not reply.get('source_message'):raise ValueError('Cite the actual spoken reply')
                return reply
        return None

    def plan_camera(self, op, args):
        """Plan the entire requested action before submitting a single robot command."""
        q = self.context.configuration.configuration
        start = self.context.images[WRIST].T_world_camera
        if op == 'observe_box':
            source = self.context.images[args.get('camera') or WRIST]
            target = localize_box(source, args['bbox_xyxy'], depth_limit=CFG['depth_limit_m'])['center']
            goal = box_pose(start, target, args.get('look_direction_world'), args.get('distance_m'),
                            args.get('level_horizon', True))
            self.environment()
            grip = {n:float(q[i]) for i,n in enumerate(self.robot.joint_names) if n not in self.mp.ik_joint_names}
            indices = [self.robot.joint_names.index(n) for n in self.mp.ik_joint_names]
            seeds = ik_seeds(q[indices], self.mp.limits[indices], CFG['ik_retries'])
            t = time.perf_counter()
            result = self.mp.ik(self.to_eef(goal[None]), reference_joints=q, gripper=grip,
                                retry_configs=seeds, num_retries=len(seeds), context=self.planning_context,
                                solver_options={'max_iterations':80})
            goals = np.unique(result.valid_solutions, axis=0)
            self.log_call('batch_ik',seeds=len(seeds),valid_solutions=len(goals),wall_s=time.perf_counter()-t)
            if not len(goals):
                raise ValueError('No feasible IK solution for this observation pose; no route was planned. Retry observe_box for the same object from another angle.')
            t = time.perf_counter()
            # These are IK branches for one observation pose, not a list of destinations.
            nearest = np.argmin(np.linalg.norm(goals[:, indices] - q[indices], axis=1))
            endpoint = goals[nearest:nearest+1]
            plans = self.mp.plan_trajectory(q, endpoint, time_limit=CFG['plan_time_limit_s'],
                                            context=self.planning_context, lock_joints=list(grip))
            paths = plans.trajectories
            self.log_call('single_goal_plan',goals=len(endpoint),valid_paths=len(paths),
                          simd_batches=plans.simd_batches,max_active_tasks=plans.max_active_tasks,
                          wall_s=time.perf_counter()-t)
            if not len(paths):
                raise ValueError('No collision-free route found to this observation pose. Retry observe_box for the same object from another angle.')
        else:
            targets = track_targets(start, args['waypoints'], self.spacing)
            self.environment()
            t = time.perf_counter()
            result = self.mp.ik_track(self.to_eef(targets)[None], q, num_retries=CFG['track_retries'],
                                      solver_options={'max_iterations':80},context=self.planning_context)
            paths = result.valid_trajectories
            self.log_call('batch_track_ik',waypoints=len(args['waypoints']),samples=len(targets),
                          seeds=CFG['track_retries'],valid_paths=len(paths),wall_s=time.perf_counter()-t)
            if not len(paths):
                raise ValueError('No complete collision-free local track; nothing executed')
        return min(paths, key=lambda path: np.linalg.norm(np.diff(path,axis=0),axis=1).sum())

    def add_shot(self, identity, kind, names, objective, start, **extra):
        shot = dict(segment_id=identity, kind=kind, object_ids=list(names), objective=objective,
                    keep_ranges=[[start,len(self.frames)]], reason=objective, **extra)
        shot['purposes'] = segment_purposes(shot)
        self.selections.append(shot)
        save(OUT/'accepted_segments.json',self.selections)
        save(OUT/'observation_plan.json',dict(segments=self.selections))

    def fixed_demo(self, identity, args):
        name = args['object_id']
        topic = subject(SPECS[name]['name'],args['part_ids'])
        detail = prompt(topic)
        key = dict(request_id=uuid.uuid4().hex, revision=0, object_id=name,
                   part_ids=args['part_ids'], action=detail, camera_ready=True)
        control = OUT/'capture_control'
        start = len(self.frames)
        save(OUT/'active_segment.json',dict(name=identity,kind='articulation',start_frame=start))
        self.step()  # Commit the parked pre-motion reference before the public request.
        save(control/'pending.json',key)
        simulated = CFG.get('simulated_demo_dialogue') is True
        with spoken_turn(Path(CFG['coordination_directory'])/'dialogue.md',topic,simulated=simulated) as turn:
            self.event('natural_language_request',text=detail)
            deadline = time.monotonic()+CFG['demo_watchdog_wall_s']
            advancing = not simulated  # Never discard an on-site person's first motion.
            while time.monotonic()<deadline:
                reply = (turn.read() if simulated else None)
                # Outside the scripted simulator response, natural-language interpretation remains available.
                manual = self.interpreted_reply(key)
                if manual and (not reply or (manual['status'] not in ('waiting','accepted','running')
                                             and reply['status'] not in ('complete','failed'))):reply = manual
                status = reply['status'] if reply else 'waiting'
                if status=='complete':
                    completion = dict(reply,request_id=key['request_id'],revision=key['revision'])
                    self.mark(identity,'articulation',start,completion=completion)
                    self.add_shot(identity,'articulation',[name],detail,start,part_ids=args['part_ids'],completion=completion)
                    (control/'pending.json').unlink()
                    (OUT/'active_segment.json').unlink()
                    self._environment_step = None
                    return
                if status not in ('waiting','accepted','running'):
                    raise RuntimeError('Demonstration interrupted: '+str(reply))
                advancing |= status in ('accepted','running')
                if advancing:self.step()  # The identical command; check speech after every received frame.
                else:time.sleep(.05)      # Simulation is parked: no throwaway sensor frames.
        raise RuntimeError('Demonstration timed out; preserve evidence and do not replay')

    def command_loop(self):
        control = OUT/'capture_control'
        dialogue = dict(path=str(Path(CFG['coordination_directory']).resolve()/'dialogue.md'))
        if instance := os.environ.get('ROBOEDEN_CAPTURE_HOST_INSTANCE'):
            dialogue.update(host_instance=instance, ready=str(Path(os.environ['ROBOEDEN_CAPTURE_SOCKET']).parent/'bridge_ready.json'))
        save(control/'dialogue.json',dialogue)
        report = None
        while True:
            token = uuid.uuid4().hex
            state = dict(state='ready', token=token, frame_id=len(self.frames)-1,
                         camera=WRIST, cameras=list(self.context.images), shots=self.selections, last_action=report,
                         T_world_camera={n:f.T_world_camera for n,f in self.context.images.items()})
            save(control/'state.json',state)
            command = control/'commands'/(token+'.json')
            deadline = time.monotonic()+CFG['review_timeout_s']
            while not command.exists():
                if time.monotonic()>deadline:
                    extension = remaining_wait(control, CFG['review_timeout_s'])
                    if extension:
                        deadline = time.monotonic() + extension
                        continue
                    if pending_clarification(control):
                        raise TimeoutError('Capture idle with a pending clarification, not a refusal or completed demonstration')
                    raise TimeoutError('Capture idle; no action received')
                time.sleep(.1)
            args = json.loads(command.read_text())
            op = args['op']
            save(control/'state.json',dict(state,state='busy',op=op))
            report = dict(op=op,token=token)
            # Validation and planning failures are actionable only before motion.
            try:
                if op=='finish_capture':
                    if pending_clarification(control):
                        raise ValueError('Clarification pending; read the public reply or explicitly account for the open question before finishing')
                    clips = select_clips(self.selections,args['model_frames'],args['keep_ranges'],SPECS,
                                         tracks=self.track_segments,frames=self.frames,wrist=WRIST)
                else:
                    identity=args['segment_id']
                    if (not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', identity)
                            or any(s['segment_id']==identity for s in self.selections)):
                        raise ValueError('Specify a fresh portable segment ID')
                    if op=='record_demonstration':
                        if (args['object_id'] not in SPECS or not args['part_ids']
                                or not all(isinstance(p,str) and p.strip() for p in args['part_ids'])
                                or args['clearance_confirmed'] is not True):
                            raise ValueError('Confirm whole-arm clearance; identify the visible target and parts')
                        subject(SPECS[args['object_id']]['name'],args['part_ids'])
                    elif op in ('observe_box','track_camera'):
                        if args['kind'] not in ('overview','object') or args['record'] not in ('endpoint','trajectory'):
                            raise ValueError('Invalid clip kind or recording mode')
                        if op=='track_camera' and args['record']!='trajectory':
                            raise ValueError('Use trajectory recording for track_camera')
                        names = [args['object_id']] if op=='observe_box' else args['object_ids']
                        if set(names)-SPECS.keys():
                            raise ValueError('Unknown observed object')
                        path = self.plan_camera(op,args)
                    else:raise ValueError('Unknown capture action')
            except (ValueError,KeyError,TypeError) as error:
                report.update(status='not_executed',reason=str(error))
                continue
            if op=='finish_capture':
                self.selections=clips
                self.model_frames=args['model_frames']
                save(OUT/'accepted_segments.json',clips)
                save(OUT/'observation_plan.json',dict(segments=clips))
                self.finish('complete')
                return
            if op=='record_demonstration':
                self.fixed_demo(identity,args)
            else:
                start=len(self.frames)
                endpoint=args['record']=='endpoint'
                self.execute(path,identity,'transition' if endpoint else args['kind'])
                if endpoint:
                    self.record()  # The measured endpoint, without another step or settling wait.
                    self.mark(identity,args['kind'],start)
                if op=='track_camera' and not endpoint:
                    self.track_segments.add(identity)
                self.add_shot(identity,args['kind'],names,args['objective'] or identity,start)
            report.update(status='completed',segment_id=identity)

    def run(self,inventory_only=False):
        try:
            self.inventory()
            self.mark('initial','static_overview',0)
            self.add_shot('initial','overview',list(SPECS),'Initial inventory and calibration reference',0,
                          purposes=['calibration_reference'])
            if inventory_only:self.finish('inventory_only')
            else:self.command_loop()
        except BaseException as error:
            if not self._finished:self.finish('failed',str(error))
            raise


def main():
    global OUT,CFG,SPECS,WRIST,DELIVERY
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--objects',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--config',default=str(DEFAULT_CONFIG))
    parser.add_argument('--bridge-socket',required=True,help='Public shared-runtime capture endpoint; never a source-scene directory')
    parser.add_argument('--inventory-only',action='store_true')
    args=parser.parse_args()
    DELIVERY=Path(args.output).resolve()
    OUT=work_directory(DELIVERY)
    if OUT.exists():raise ValueError('Use a new delivery/work directory; never resume uncertain motion')
    if any((DELIVERY/name).exists() for name in ('frames.json','frames.jsonl','result.json')):raise ValueError('Use a fresh output directory')
    CFG=json.loads(Path(args.config).read_text());WRIST=CFG['camera_name']
    objects=json.loads(Path(args.objects).read_text())['objects']
    SPECS={o['object_id']:o for o in objects}
    if not SPECS or len(SPECS)!=len(objects) or any(not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name) for name in SPECS):parser.error('Observed objects need unique portable IDs')
    if any('bbox_xyxy' not in o for o in objects):parser.error('Annotate each visible target with bbox_xyxy on the initial image')
    DELIVERY.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=False)
    try:
        with stop_signals():
            try:
                Capture(CaptureSessionClient(args.bridge_socket,
                    host_instance=os.environ.get('ROBOEDEN_CAPTURE_HOST_INSTANCE'))).run(args.inventory_only)
            except BaseException as error:
                # Constructor failures can occur before run() owns cleanup.
                if (OUT/'recording.json').exists() and not (OUT/'result.json').exists():
                    recover(OUT,error=str(error))
                raise
    except CaptureInterrupted as error:
        raise SystemExit(128+error.signum)

if __name__=='__main__':main()
