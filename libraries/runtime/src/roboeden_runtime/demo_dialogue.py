"""Ordinary public speech for a parked demonstration; no public IDs or control messages."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path


def subject(name, parts):
    def label(s):
        if not isinstance(s, str) or len(s.splitlines()) != 1 or not s.strip():
            raise ValueError('Use a short, single-line visible name')
        return ' '.join(s.replace('_', ' ').split())
    def definite(s):
        s = label(s)
        return s if s.casefold().startswith('the ') else 'the ' + s
    return ', '.join(definite(p) for p in parts) + ' on ' + definite(name)


def prompt(topic):
    return f'Please demonstrate {topic}.'


def notice(topic, status):
    return {'accepted': f'Starting the demonstration of {topic}.',
            'complete': f'Finished demonstrating {topic}.',
            'failed': f'I could not complete the demonstration of {topic}.'}[status]


@contextmanager
def spoken_turn(path, topic, *, simulated):
    """The only visible request is one sentence. The byte lock dies with the recorder.

    POSIX record locks are process-scoped: use this one descriptor for all recorder
    access to the transcript until the turn ends. The server checks the final newline
    of this particular request, not a global live/dead flag.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b', buffering=0) as stream:
        stream.write(f'\n\nRecording side: {prompt(topic)}\n'.encode())
        end = stream.tell()
        if simulated:
            fcntl.lockf(stream, fcntl.LOCK_EX, 1, end - 1, os.SEEK_SET)
        yield SpokenReplies(stream, end, topic)


class SpokenReplies:
    def __init__(self, stream, cursor, topic):
        self.stream, self.cursor, self.topic = stream, cursor, topic
        self.latest = None

    def read(self):
        self.stream.seek(self.cursor)
        for raw in self.stream.readlines():
            if not raw.endswith(b'\n'):
                break
            self.cursor += len(raw)
            line = raw.decode().strip()
            for status in ('accepted', 'complete', 'failed'):
                if line == 'Demonstration side: ' + notice(self.topic, status):
                    self.latest = dict(status=status, source_message=line)
        return self.latest


def recorder_present(stream, newline):
    try:
        fcntl.lockf(stream, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, newline, os.SEEK_SET)
    except BlockingIOError:
        return True
    fcntl.lockf(stream, fcntl.LOCK_UN, 1, newline, os.SEEK_SET)
    return False
