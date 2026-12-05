"""SAPIEN bridge host. Natural-language dialogue; agent-owned private control files."""
def serve(output, public_output, *, scene_config, robot_config, camera_config,
          camera_name, capture_config, scene_builder=None, initial_joints=None,
          demo_config=None, seed=0, control_freq=20, physics_freq=2000,
          host_instance=None, restarted=False):
 import json,socket,os
 from roboeden_runtime.capture_transport import CaptureSessionHost
 from roboeden_runtime._io import atomic_json
 from roboeden_runtime.capture_release import session_end, RELEASE_EXIT
 from pathlib import Path
 from host_setup import load_scene,prepare_robot,movable_articulations,joint_travel_at_reset
 from demo_driver import DemoDriver
 from spoken_demo import SpokenDemonstrator
 from roboeden_simulator_bridge import PhysicsConfig,PhysicsBackend,SimulatorBridge
 out=Path(output).resolve();public=Path(public_output).resolve()
 if public.is_relative_to(out) or out.is_relative_to(public):raise ValueError('Public and private output directories must be disjoint')
 from roboeden_runtime.experiment_trace import claim_fresh_host, fresh_host_path
 if len(os.fsencode(public/'bridge.sock'))>=108:raise ValueError('Public socket path is too long; choose a shorter run name')
 if host_instance is None:
  if not fresh_host_path(out) or public.exists():raise FileExistsError('Use new private and public directories for every host session')
  claim_fresh_host(out);public.mkdir(parents=True)
  publish_robot=prepare_robot
 else:
  from scene_instance import managed_robot
  def publish_robot(*args):return managed_robot(prepare_robot,*args)
 definition=load_scene(scene_config,out/'host',scene_builder)
 robot_id,robot_copy=publish_robot(robot_config,camera_config,camera_name,public,initial_joints)
 capture_cfg=json.loads(Path(capture_config).read_text())
 [capture_cfg.pop(key,None) for key in ('robot_configs','robot_id')]
 capture_cfg['simulated_demo_dialogue']=True
 capture_cfg.update(robot_selection=str(robot_copy/'robot_config.json'),camera_config='capture_cameras.json',camera_name=camera_name,coordination_directory=str(public/'coordination'))
 atomic_json(public/'capture_config.json',capture_cfg)
 demo_settings=json.loads(Path(demo_config).read_text()) if demo_config else None
 (out/'deployment.json').write_text(json.dumps(dict(scene_config=str(Path(scene_config).resolve()),scene_builder=str(Path(scene_builder).resolve()) if scene_builder else None,robot_config=str(Path(robot_config).resolve()),camera_config=str(Path(camera_config).resolve()),camera_name=camera_name,initial_joints=str(Path(initial_joints).resolve()) if initial_joints else None,capture_config=str(Path(capture_config).resolve()),demo_config=str(Path(demo_config).resolve()) if demo_config else None,seed=seed,control_freq=control_freq,physics_freq=physics_freq),indent=2)+'\n')
 control=out/'scene_control';control.mkdir(exist_ok=True);dialogue=public/'coordination';dialogue.mkdir(exist_ok=True)
 seen=set();last_status=None;last_payload=None
 def say(text):
  with (dialogue/'dialogue.md').open('a') as f:f.write('\n\nDemonstration side: '+text+'\n')
 def interpret_private_action(speech_only=False):
  # The scene agent reads natural language then writes its own tool directive.
  # This is not a message format required of the human or capture agent.
  p=control/'action.json'
  try:action=json.loads(p.read_text())
  except (FileNotFoundError,json.JSONDecodeError):return
  if speech_only and (not isinstance(action,dict) or action.get('action') not in ('say','map_demo','decline_demo')):return
  key=action['action_id']
  if key in seen:return
  if not action.get('source_message'):raise ValueError('Scene action must cite the natural-language request')
  seen.add(key)
  if action['action']=='say':say(action['message']);return
  if action['action'] in ('map_demo','decline_demo'):
   target=(action['object_id'],action['joint_names']) if action['action']=='map_demo' else None
   spoken.mapped(action.get('turn'),target);return
  if action['action']=='start_demo' and spoken.turn:
   source=action['source_message']
   if spoken.turn['state'] in ('accepted','running','needs_mapping') or ('Please demonstrate '+spoken.turn['topic']+'.') in source:
    return  # Do not duplicate a standard spoken turn via legacy actuation.
  if action['action'] in ('start_demo','stop_demo') and driver is None:
   reply={'status':'unsupported','reason':'No joint demonstration driver is configured for this deployment.'}
   (control/'status.json').write_text(json.dumps(reply,indent=2)+'\n')
   say('Articulation demonstrations are not enabled in this deployment. I have not executed the request. Please confirm supported operations with the scene side.');return
  if action['action']=='start_demo':
   if not action.get('plan_description'):raise ValueError('Scene agent must confirm exactly the requested visible parts in natural language')
   say(action['plan_description'])
   driver.request(action['private_request'])
  elif action['action']=='stop_demo':driver.stop('failed','The demonstration was stopped as requested.')
  else:raise ValueError('Unknown private scene action')
 def publish_status():
  nonlocal last_status,last_payload
  if driver is None:return
  reply=driver.status();status=reply['status']
  if reply==last_payload:return
  atomic_json(control/'status.json',reply)
  last_payload=reply
  signature=(reply.get('request_id'),reply.get('revision'),status)
  if signature==last_status:return
  last_status=signature
  if spoken.turn and reply.get('request_id')==spoken.turn['id']:return
  if status=='accepted':say('I am executing the requested demonstration command sequence.')
  elif status=='complete':say('The requested demonstration command sequence has finished.')
  elif status=='failed':say('The demonstration stopped and is incomplete. '+reply.get('reason','Execution ended with an error.'))
 driver=None;spoken=None
 class Backend(PhysicsBackend):
  def step(self,command):
   spoken.poll(step=True);interpret_private_action();publish_status()
   if driver is not None:driver.before_step(command.positions)
   result=super().step(command)
   if driver is not None:driver.after_step()
   spoken.after_step();publish_status();return result
 backend=Backend(PhysicsConfig(robot_dir=str(robot_copy),camera_config='capture_cameras.json',default_scene=False,max_episode_steps=None,validate_joint_targets=False,control_freq=control_freq,physics_freq=physics_freq),scene_definition=definition)
 with SimulatorBridge(backend, validate_commands=False) as bridge:
  observation=bridge.reset(seed=seed)
  names=movable_articulations(backend.scene)
  travel=joint_travel_at_reset(backend.scene,names)
  atomic_json(control/'scene_info.json',dict(
      articulations=names,joint_travel=travel,
      interlocked_joint_pairs=(demo_settings or {}).get('interlocked_joint_pairs',{}),
      demonstration_enabled=bool(names and demo_settings is not None),
      scope='Configured joint travel at reset is not a clearance check or a verified outcome.'))
  if names and demo_settings is not None:driver=DemoDriver(backend,demo_settings)
  aliases=dict((demo_settings or {}).get('spoken_aliases',{}))
  if scene_builder and Path(scene_config).suffix.lower()=='.json':
   layout=json.loads(Path(scene_config).read_text())
   if isinstance(layout,dict):aliases.update(layout.get('spoken_aliases',{}))
  spoken=SpokenDemonstrator(dialogue,control,driver,travel,aliases,say)
  if driver is None:(control/'status.json').write_text(json.dumps({'status':'disabled','reason':'No movable scene articulations or no demo-config supplied'})+'\n')
  import cv2
  for frame in observation.images:
   cv2.imwrite(str(public/f'initial_{frame.name}.jpg'),cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR))
  guard={} if host_instance is None else {'host_instance':host_instance}
  endpoint=CaptureSessionHost(bridge,observation,bridge.robot_info,[f.name for f in observation.images],check_expected_step=False,**guard)
  socket_path=public/'bridge.sock'
  if socket_path.exists():raise FileExistsError('Existing endpoint; inspect before removing it')
  with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
   listener.bind(str(socket_path));os.chmod(socket_path,0o600);listener.listen(4);listener.settimeout(.5)
   ready=public/'bridge_ready.json'
   try:
    state=dict(state='ready',socket_path=str(socket_path),protocol='roboeden_runtime.capture_transport v1',camera_config=str(public/'robot_cameras.json'),reset_semantics='No reset; observe current state, never replay after reconnect')
    if host_instance is not None:
     state.update(host_instance=host_instance,restarted=restarted,reset_semantics='Each restart creates a fresh world. Start a new capture run; do not replay.')
     if restarted:
      say(f'The simulation host restarted into a fresh world (instance {host_instance}). Preserve any previous recording, release its owner, and start a new capture run. No motion or demonstration was replayed.')
    atomic_json(ready,state)
    print('Public capture endpoint ready.',flush=True)
    while True:
     if session_end(public,host_instance):
      print('Capture released. Ending this simulation session.',flush=True)
      return RELEASE_EXIT
     # Speech needs no physics ticks. Leave motion directives for Backend.step.
     spoken.poll();interpret_private_action(speech_only=True)
     try:connection,_=listener.accept()
     except socket.timeout:continue
     with connection:
      connection.settimeout(120);endpoint.handle(connection)
   finally:
    socket_path.unlink(missing_ok=True)
    atomic_json(ready,dict(state='closed',**guard))
