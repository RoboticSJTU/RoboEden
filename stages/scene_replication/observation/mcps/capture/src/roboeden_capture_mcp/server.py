"""Thin acquisition MCP. Run inside the capture stage sandbox."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from functools import wraps
from inspect import signature
from pydantic import TypeAdapter
from .owner import request
import base64
import signal
from datetime import datetime, timezone
import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent, ImageContent
from roboeden_runtime.capture_transport import CaptureSessionClient
from roboeden_runtime.observation import observation_payload, png_bytes
from roboeden_capture.recording import save_json, read_frames, recover
from roboeden_capture.clarification import pending as pending_clarification
from roboeden_capture.delivery import work_directory
from typing import Literal
from typing_extensions import TypedDict, NotRequired

class Waypoint(TypedDict):
    offset_world_m: NotRequired[list[float]]
    direction_world: NotRequired[list[float]]
    distance_m: NotRequired[float]
    look_direction_world: NotRequired[list[float]]


mcp=FastMCP('capture',instructions='Inspect public RGB-D. Use observe_box to position the wrist. Keep the image upright; choose the viewing side and elevation freely. Record the overview and modeling features for every object with local track_camera trajectories. No automatic sweeps. Record demonstrations only from a safe fixed view. Query status after disconnect; never replay uncertain motion.')
_process=None
_output=None
_log=None
OWNER_TOOLS={}


def owner_tool(fn):
    """Expose the existing MCP schema; keep process ownership outside stdio."""
    spec=signature(fn)
    adapter=TypeAdapter(spec.return_annotation)
    OWNER_TOOLS[fn.__name__]=(fn,adapter)
    @wraps(fn)
    def proxy(*args,**kwargs):
        bound=spec.bind(*args,**kwargs)
        return adapter.validate_python(request(fn.__name__,bound.arguments))
    mcp.tool()(proxy)
    return fn


def lifecycle(event, **details):
    path=_output/'capture_lifecycle.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    rows.append(dict(event=event,time_utc=datetime.now(timezone.utc).isoformat(),**details))
    save_json(path,rows)

@owner_tool
def get_observation()->list[TextContent | ImageContent]:
    """Read measured public RGB-D and robot state without moving or resetting."""
    if _process is not None and _process.poll() is None:
        raise RuntimeError('Capture owns control; inspect its recorded frames instead')
    instance=os.environ.get('ROBOEDEN_CAPTURE_HOST_INSTANCE')
    pin={'host_instance':instance} if instance else {}
    observation,info=CaptureSessionClient(os.environ['ROBOEDEN_CAPTURE_SOCKET'],**pin).get_observation()
    output=Path(os.environ['ROBOEDEN_CAPTURE_OUTPUT'])/uuid.uuid4().hex
    output.mkdir(parents=True,exist_ok=False)
    metadata=observation_payload(observation,None)
    images=[]
    for index,(frame,item) in enumerate(zip(observation.images,metadata['images'])):
        rgb=png_bytes(frame.rgb);rgb_path=output/f'{index}_rgb.png';depth_path=output/f'{index}_depth.npy'
        rgb_path.write_bytes(rgb);np.save(depth_path,frame.depth,allow_pickle=False)
        item.pop('rgb_png');item.pop('depth_f32_le')
        item.update(rgb_path=str(rgb_path),depth_path=str(depth_path))
        images.append(ImageContent(type='image',data=base64.b64encode(rgb).decode(),mimeType='image/png'))
    result=dict(observation=metadata,control_dt=info.control_dt)
    (output/'observation.json').write_text(json.dumps(result,indent=2)+'\n')
    return [TextContent(type='text',text=json.dumps(result)),*images]

@owner_tool
def start_capture(objects_json:str,output_directory:str,config_json:str,inventory_only:bool=False)->dict:
    """Record initial RGB-D without motion, then wait for agent-directed shots. Paths must be absolute and output new; boxes come from initial public RGB."""
    global _process,_output,_log
    if _process is not None:
        raise RuntimeError('This owner already started a recorder; query capture_status, never replay start')
    for path in (objects_json,config_json):
        if not Path(path).is_absolute() or not Path(path).is_file():raise ValueError('Existing absolute input required')
    output=Path(output_directory)
    if not output.is_absolute() or output.exists() or work_directory(output).exists():raise ValueError('New absolute output and work directory required')
    output.mkdir(parents=True);_output=output
    _log=(output/'capture.log').open('wb')
    argv=[sys.executable,'-m','roboeden_capture.capture','--bridge-socket',os.environ['ROBOEDEN_CAPTURE_SOCKET'],'--objects',objects_json,'--config',config_json,'--output',str(output)]
    if inventory_only:argv.append('--inventory-only')
    try:
        _process=subprocess.Popen(argv,stdout=_log,stderr=subprocess.STDOUT,start_new_session=True)
    except BaseException:
        _log.close()
        raise
    lifecycle('started',pid=_process.pid,argv=argv)
    return dict(status='running',pid=_process.pid,output=str(output))

@owner_tool
def capture_status()->dict:
    """Report process state and preserved results, not autonomous success by inference."""
    if _process is None:return dict(status='not_started')
    code=_process.poll()
    if code is not None and _log is not None:_log.close()
    work=work_directory(_output)
    if not work.exists():work=_output # Legacy interrupted evidence remains readable.
    delivery_result=_output/'result.json'
    result=delivery_result if delivery_result.exists() else work/'result.json'
    # A completed work index alone never certifies the exported recording.
    unfinished = not delivery_result.exists() or json.loads(delivery_result.read_text()).get('status')=='finalizing'
    if code is not None and unfinished and (work/'recording.json').exists():
        result=work/'result.json'
        if not result.exists() or json.loads(result.read_text()).get('status')!='incomplete':
            recover(work,error=f'Capture exited with code {code}; offline work recovery only, no approved delivery or motion')
            lifecycle('recovered_after_exit',exit_code=code)
    state_path=work/'capture_control/state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else None
    if state and state['state']=='ready' and (state_path.parent/'commands'/(state['token']+'.json')).exists():
        state['state']='queued'
    return dict(status='running' if code is None else 'exited',exit_code=code,output=str(_output),
                working_directory=str(work),capture=state,pending_clarification=pending_clarification(work/'capture_control'),
                committed_frames=len(read_frames(work)) if (work/'frames.jsonl').exists() else 0,
                result=json.loads(result.read_text()) if result.exists() else None)

@owner_tool
def get_capture_review(frame_ids:list[int] | None=None,camera:str='')->list[TextContent | ImageContent]:
    """Inspect committed source images, defaulting to the latest frame and wrist camera."""
    if _output is None:raise RuntimeError('No owned capture')
    work=work_directory(_output)
    if not (work/'rgb').is_dir() and (_output/'rgb').is_dir():
        work=_output  # Successful cleanup removed the work images; resolve retained source IDs.
    rows=read_frames(work)
    by_source={row.get('source_frame_id',row['frame_id']):row for row in rows}
    if frame_ids is None:frame_ids=[next(reversed(by_source))] if rows else []
    camera=camera or json.loads((work/'recording.json').read_text())['wrist']
    contents=[]
    for index in frame_ids:
        if type(index) is not int or index not in by_source:raise ValueError('Unknown or unretained source frame')
        row=by_source[index]
        path=work/row['rgb_paths'][camera]
        contents.extend([TextContent(type='text',text=json.dumps(dict(source_frame_id=index,time_s=row['time_s'],
                            camera=camera,T_world_camera=row['T_world_camera'][camera]))),
                         ImageContent(type='image',data=base64.b64encode(path.read_bytes()).decode(),mimeType='image/png')])
    return contents


def queue_action(op, args):
    if _output is None or _process is None or _process.poll() is not None:raise RuntimeError('No running capture')
    control=work_directory(_output)/'capture_control'
    state=json.loads((control/'state.json').read_text())
    token=args['token']
    if state['state']!='ready' or token!=state['token']:raise ValueError('Busy or stale observation; check status')
    path=control/'commands'/(token+'.json')
    # All owner requests are serialized. Keep this receipt even after execution.
    if path.exists():raise ValueError('Already submitted; check status, never replay')
    save_json(path,dict(args,op=op))
    return dict(status='queued',token=token,op=op)

@owner_tool
def observe_box(token:str,segment_id:str,bbox_xyxy:list[int],object_id:str,
                look_direction_world:list[float]|None=None,distance_m:float|None=None,camera:str='',
                record:Literal['endpoint','trajectory']='endpoint',kind:Literal['object','overview']='object',
                objective:str='',level_horizon:bool=True)->dict:
    """Reach one observation pose for one object, not a sequence of viewpoints. Box coordinates are native pixels in the current source image; depth localizes the target. Direction is world eye-to-target; distance is in metres. Omitted values retain the current viewing side and target distance. level_horizon sets roll only, without changing the requested optical direction. Positioning images are previews; follow with track_camera to film."""
    return queue_action('observe_box',locals())

@owner_tool
def track_camera(token:str,segment_id:str,waypoints:list[Waypoint],object_ids:list[str],
                 record:Literal['trajectory']='trajectory',kind:Literal['object','overview']='object',
                 objective:str='')->dict:
    """Record a small continuous camera move from the current observation position, not a transit to another object. Give each displacement as offset_world_m or direction_world + distance_m, relative to the previous eye in world axes. Optional look_direction_world aims the optical axis; otherwise preserve orientation. No auto-return."""
    return queue_action('track_camera',locals())

@owner_tool
def record_demonstration(token:str,segment_id:str,object_id:str,part_ids:list[str],clearance_confirmed:bool)->dict:
    """From a clear parked pose, name the visible object and parts. Ask for their standard demonstration and return in one sentence; no custom instructions or travel confirmation. Hold the camera throughout."""
    return queue_action('record_demonstration',locals())

@owner_tool
def finish_capture(token:str,model_frames:dict[str,int],keep_ranges:dict[str,list[list[int]]]|None=None)->dict:
    """Export reviewed overview and modeling videos. For the reconstruction index, map each object to a source frame inside its labeled track video. Optional per-shot half-open ranges trim the video; [] discards a shot. Keep calibration frame zero."""
    return queue_action('finish_capture',dict(token=token,model_frames=model_frames,keep_ranges=keep_ranges or {}))

@owner_tool
def stop_capture()->dict:
    """Request graceful stop of this owned recorder only; never stop/reset the host or replay motion."""
    if _process is None or _process.poll() is not None:
        return capture_status()
    lifecycle('stop_requested',signal='SIGTERM',pid=_process.pid)
    _process.send_signal(signal.SIGTERM)
    return dict(status='stopping',output=str(_output),next='Poll capture_status; interrupted capture is not workflow success')

def main():mcp.run(transport='stdio')
if __name__=='__main__':main()
