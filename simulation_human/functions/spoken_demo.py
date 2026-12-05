"""Simulated demonstrator: respond directly to familiar speech; defer ambiguity to its agent."""
from pathlib import Path
from roboeden_runtime._io import atomic_json
from roboeden_runtime.demo_dialogue import notice, recorder_present


def normalized(text):
    return ' '.join(text.casefold().replace('_', ' ').replace('-', ' ').split()).removeprefix('the ')


class SpokenDemonstrator:
    def __init__(self, folder, control, driver, articulations, aliases, say):
        self.path = Path(folder) / 'dialogue.md'
        self.path.touch(exist_ok=True)
        self.cursor = self.path.stat().st_size  # Never act on a previous world's speech.
        self.control, self.driver, self.say = Path(control), driver, say
        self.articulations, self.aliases = articulations, aliases
        self.turn = None

    def resolve(self, topic):
        parts, sep, obj = topic.rpartition(' on ')
        if not sep:
            return None
        def matches(label, primary, aliases):
            return normalized(label) in {normalized(s) for s in (primary, *aliases)}
        # Private IDs can be misleading (e.g. two drawers whose positions were swapped).
        # Only explicitly bound public object names authorize the fast path.
        objects = [n for n in self.articulations if n in self.aliases
                   and normalized(obj) in {normalized(s) for s in self.aliases[n].get('names', [])}]
        if len(objects) != 1:
            return None
        name, = objects
        mapping = self.aliases.get(name, {}).get('parts', {})
        joints = []
        for label in parts.split(', '):
            found = [j['joint'] for j in self.articulations[name] if matches(label, j['joint'], mapping.get(j['joint'], []))]
            if len(found) != 1 or found[0] in joints:
                return None
            joints += found
        return name, joints

    def mapped(self, key, target):
        t = self.turn
        if not t or t['id'] != key or t['state'] != 'needs_mapping':
            return False  # Already served, withdrawn, or from a prior request.
        if target is None:
            self.report('failed')
            return True
        name, joints = target
        known = {j['joint'] for j in self.articulations.get(name, [])}
        if not joints or not set(joints) <= known or len(set(joints)) != len(joints):
            self.report('failed')
            return True
        t.update(target=(name, joints))
        self.report('accepted')
        return True

    def report(self, state):
        self.turn['state'] = state
        atomic_json(self.control/'spoken_demo.json', self.turn)
        if state in ('accepted', 'complete', 'failed'):
            self.say(notice(self.turn['topic'], state))

    def poll(self, *, step=False):
        with self.path.open('r+b') as stream:
            stream.seek(self.cursor)
            for raw in stream.readlines():
                if not raw.endswith(b'\n'):
                    break
                self.cursor += len(raw)
                line = raw.decode().strip()
                prefix = 'Recording side: Please demonstrate '
                if line.startswith(prefix) and line.endswith('.'):
                    if self.turn and self.turn['state'] == 'running' and self.driver and self.driver.active:
                        self.driver.stop('failed', 'The original recording turn ended.')
                    self.turn = dict(id=str(self.cursor), topic=line[len(prefix):-1],
                                     newline=self.cursor-1, state='new')
            t = self.turn
            if not t or t['state'] in ('complete', 'failed', 'abandoned'):
                return
            if not recorder_present(stream, t['newline']):
                # A writer can be preempted between appending the question and locking its newline.
                if t['state'] != 'new':
                    if t['state'] == 'running' and self.driver and self.driver.active:
                        self.driver.stop('failed', 'The original recording turn ended.')
                    self.report('abandoned')
                return
            if t['state'] == 'new':
                self.report('needs_mapping')
                if self.driver is None:
                    self.report('failed')
                elif target := self.resolve(t['topic']):
                    self.mapped(t['id'], target)
                else:
                    self.say(f"Let me identify {t['topic']}.")
            if step and t['state'] == 'accepted':
                name, joints = t['target']
                try:
                    reply = self.driver.request(dict(request_id=t['id'], revision=0,
                                                     object_id=name, joint_names=joints))
                except (ValueError, KeyError):
                    self.report('failed')
                    return
                self.report('running' if reply['status'] == 'accepted' else 'failed')

    def after_step(self):
        if self.turn and self.turn['state'] == 'running':
            state = self.driver.reply['status']
            if state in ('complete', 'failed'):
                self.report(state)
