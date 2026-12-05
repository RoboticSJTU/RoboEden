"""Sequential trusted-local inference server, independent of campaign processes."""
import json
import os
from pathlib import Path
import sys
import time
import uuid
from multiprocessing.connection import Listener
from multiprocessing import AuthenticationError


def serve(directory):
    directory = Path(directory);spec = json.loads((directory/'spec.json').read_text())
    os.umask(0o077)
    instance = uuid.uuid4().hex; resource = None; loads = 0; load_s = 0.; requests = 0
    socket = directory/'worker.sock'
    with Listener(str(socket), family='AF_UNIX', authkey=(directory/'key').read_bytes()) as listener:
        running = True
        while running:
            try: connection = listener.accept()
            except (EOFError, OSError, AuthenticationError): continue
            with connection:
                try:
                    method,args,kwargs = connection.recv();start=time.perf_counter()
                    if method == 'status':
                        value = dict(instance_id=instance,pid=os.getpid(),model=spec['model'],loads=loads,load_s=load_s,requests=requests,
                                     network_initialized=bool(resource is not None and
                                         resource._network.initialized))
                    elif method == 'stop':
                        value=True;running=False
                    else:
                        allowed = {'warmup','generate','generate_with_diagnostics','collision_vertices'}
                        if method not in allowed: raise ValueError('Unsupported inference operation')
                        if resource is None:
                            began=time.perf_counter()
                            from roboeden_grasping import GraspGenerator
                            loaded=GraspGenerator(**spec['options'])
                            resource=loaded
                            loads+=1;load_s+=time.perf_counter()-began
                        if method=='warmup':
                            resource.warmup()
                            value=True
                        elif method == 'generate_with_diagnostics':
                            result = resource.generate(*args, **kwargs)
                            value = dict(result=result, collision_vertices=resource.collision_vertices(),
                                diagnostics={key: resource.diagnostics[key]
                                for key in ('backend', 'returned', 'network_initialized', 'total_s',
                                            'camera_name', 'camera_K', 'sampling')})
                        else: value=getattr(resource,method)(*args,**kwargs)
                        requests+=1
                    response=dict(ok=True,value=value,elapsed_s=time.perf_counter()-start)
                except Exception as e:
                    response=dict(ok=False,error=f'{type(e).__name__}: {e}')
                try: connection.send(response)
                except (BrokenPipeError,EOFError,OSError): pass
    socket.unlink(missing_ok=True)


if __name__=='__main__':serve(sys.argv[1])
