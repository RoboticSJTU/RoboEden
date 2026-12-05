"""Host-owned action admission shared by product MCP and task runner."""
from pathlib import Path
import fcntl
import json
import os
from ._io import atomic_json


def admit(path, tool):
    """Record each admitted call before dispatch; STOP remains authoritative."""
    path=Path(path)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(path.read_text())
        if Path(state['stop_file']).exists():raise RuntimeError('external_stop')
        state['used']+=1
        state.setdefault('selected_skills',[]).append(dict(index=state['used'],tool=tool))
        atomic_json(path,state)
        return state['used']


def limited_server(base):
    """Keep registration and schemas unchanged; gate actual MCP dispatch only."""
    class Server(base):
        async def call_tool(self,name,arguments):
            path=os.environ.get('ROBOEDEN_ACTION_GATE')
            if path:admit(path,name)
            return await super().call_tool(name,arguments)
    return Server
