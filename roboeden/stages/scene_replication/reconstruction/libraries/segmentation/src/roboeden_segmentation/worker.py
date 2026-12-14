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
                                     network_initialized=resource is not None)
                    elif method == 'stop':
                        value=True;running=False
                    else:
                        allowed = {'warmup','segment','segment_instances','prepare_image','segment_prepared','release_image'}
                        if method not in allowed: raise ValueError('Unsupported inference operation')
                        if resource is None:
                            began=time.perf_counter()
                            import roboeden_segmentation as loaded
                            loaded.initialize(**spec['options'])
                            resource=loaded
                            loads+=1;load_s+=time.perf_counter()-began
                        if method=='warmup':
                            value=True
                        else: value=getattr(resource,method)(*args,**kwargs)
                        requests+=1
                    response=dict(ok=True,value=value,elapsed_s=time.perf_counter()-start)
                except Exception as e:
                    response=dict(ok=False,error=f'{type(e).__name__}: {e}')
                try: connection.send(response)
                except (BrokenPipeError,EOFError,OSError): pass
    socket.unlink(missing_ok=True)


if __name__=='__main__':serve(sys.argv[1])
