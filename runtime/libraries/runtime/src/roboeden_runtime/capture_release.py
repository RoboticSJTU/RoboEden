"""Session lifecycle, separate from a spoken demo's completion or a quiet wait."""
import json
from pathlib import Path

from ._io import atomic_json

RELEASE_EXIT = 42  # Successful managed shutdown; do not restart this instance.
END_FILE = 'capture_session_end.json'


def session_end(public, instance):
    try:
        value = json.loads((Path(public) / 'coordination' / END_FILE).read_text())
    except FileNotFoundError:
        return None
    if (isinstance(value, dict) and value.get('state') == 'ended'
            and 'host_instance' in value and value['host_instance'] == instance
            and value.get('reason') in ('capture_released', 'operator_stop')):
        return value
    return None


def announce_end(public, instance, reason):
    public = Path(public)
    try:
        ready = json.loads((public / 'bridge_ready.json').read_text())
    except FileNotFoundError:
        ready = {}
    if ready.get('host_instance') != instance:
        return False  # Releasing a stale owner must never stop a replacement world.
    if session_end(public, instance):
        return True
    lines = {
        'capture_released': 'Recording side: Capture has released the interface. This recording session is over.',
        'operator_stop': 'Demonstration side: The operator has ended this session.'
    }
    line = lines[reason]
    folder = public/'coordination'
    folder.mkdir(exist_ok=True)
    atomic_json(folder/END_FILE, dict(state='ended',host_instance=instance,reason=reason,message=line))
    with (folder/'dialogue.md').open('a') as stream:
        stream.write('\n\n' + line + '\n')
    return True
