"""Request-scoped simulated human actuation; execute the timed command sequence."""
from copy import deepcopy
import numpy as np


class DemoDriver:
    def __init__(self, backend, config):
        self.backend, self.cfg = backend, config
        self.active = None
        self.reply = {'status': 'idle'}
        self.history = {}
        self.held_drives = {}

    def request(self, message):
        key = (message['request_id'], int(message['revision']))
        if key in self.history:
            return deepcopy(self.history[key])
        if self.active:
            raise ValueError('A demonstration is already running')
        name = message['object_id']
        if not isinstance(key[0], str) or not key[0] or key[1] < 0:
            raise ValueError('Invalid private request identity')
        if name not in self.backend.scene._robots or name == 'robot':
            raise ValueError('Unknown furniture target')
        art = self.backend.scene._robots[name]['robot']
        joints = art.get_active_joints()
        names = [joint.name for joint in joints]
        selected = message.get('joint_names')
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(names):
            raise ValueError('Explicit valid joint selection is required; never default to all joints')
        interlock = self.cfg.get('interlocked_joint_pairs', {}).get(name)
        if interlock is not None:
            pair = interlock['joints']
            tolerances = np.asarray(interlock['endpoint_tolerances'], dtype=float)
            if (len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(names)
                    or tolerances.shape != (2,) or not np.isfinite(tolerances).all()
                    or np.any(tolerances <= 0)):
                raise ValueError('Interlocked demonstrations need two named joints and positive endpoint tolerances')
            if set(selected) != set(pair):
                reply = dict(request_id=key[0], revision=key[1], object_id=name, status='failed',
                             reason='The interlocked joints must be requested together.')
                self.reply = self.history[key] = reply
                return deepcopy(reply)
            selected = pair
        selection = [names.index(n) for n in selected]
        durations = np.array([self.cfg[k] for k in ('opening_s', 'closing_s', 'hold_s')])
        if not np.isfinite(durations).all() or np.any(durations[:2] <= 0) or np.any(durations[2:] < 0):
            raise ValueError('Demonstration durations must be finite; opening/closing must be positive')
        reply = dict(request_id=key[0], revision=key[1], object_id=name)
        q = art.get_qpos().copy()
        limits = art.get_qlimits()
        # Legal targets may differ from measured limit states by solver roundoff.
        # This clips commands only; measured scene state is never reset.
        initial = np.clip(q, limits[:, 0], limits[:, 1])
        endpoints = {i: float(limits[i, np.argmax(np.abs(limits[i] - q[i]))]) for i in selection}
        if interlock is not None:
            if np.any(np.abs(q[selection] - limits[selection, 0]) > tolerances):
                reply.update(status='failed', reason='The interlocked demonstration must start with both joints closed.')
                self.reply = self.history[key] = reply
                return deepcopy(reply)
            initial[selection] = limits[selection, 0]
            endpoints = {i: float(limits[i, 1]) for i in selection}
        drives = {i: dict(stiffness=joints[i].stiffness, damping=joints[i].damping,
                          force_limit=joints[i].force_limit, mode=joints[i].drive_mode,
                          target=float(joints[i].get_drive_target()[0]),
                          velocity=float(joints[i].get_drive_velocity_target()[0])) for i in selection}
        restore = {i: self.held_drives.get(name, {}).get(i, properties) for i, properties in drives.items()}
        # Supplied furniture remains passive outside human demonstrations.
        # Preserve its URDF effort limits; only the explicitly named joints are actuated.
        try:
            for i in selection:
                joints[i].set_drive_property(stiffness=self.cfg.get('drive_stiffness', 400.),
                                             damping=self.cfg.get('drive_damping', 40.),
                                             force_limit=drives[i]['force_limit'], mode='force')
                joints[i].set_drive_target(float(initial[i]))
                joints[i].set_drive_velocity_target(0.)
        except Exception:
            self._restore_drives(joints, drives)
            raise
        obs = self.backend.get_observation()
        self.active = dict(key=key, name=name, art=art, joints=joints, selection=selection,
                           initial=initial, limits=limits.copy(), endpoints=endpoints, drives=restore, index=0,
                           phase='opening', phase_start=obs.sim_time, measurements={},
                           tolerances=tolerances if interlock is not None else None)
        reply.update(status='accepted', measured_joints=[])
        self.reply = reply
        self.history[key] = deepcopy(reply)
        return deepcopy(reply)

    @staticmethod
    def _restore_drives(joints, drives):
        for i, properties in drives.items():
            joints[i].set_drive_property(**{k: properties[k] for k in ('stiffness', 'damping', 'force_limit', 'mode')})
            joints[i].set_drive_target(properties['target'])
            joints[i].set_drive_velocity_target(properties['velocity'])

    def before_step(self, command):
        if self.active is None:
            return
        a = self.active
        i = a['selection'][a['index']]
        if a['tolerances'] is not None and a['index'] == 1:
            door = a['selection'][0]
            if a['art'].get_qpos()[door] < a['endpoints'][door] - a['tolerances'][0]:
                self.stop('failed', 'The outer joint did not stay open; interlocked motion stopped.')
                return
        elapsed = self.backend.get_observation().sim_time - a['phase_start']
        phase = a['phase']
        if phase in ('opening', 'closing'):
            duration = self.cfg['opening_s' if phase == 'opening' else 'closing_s']
            control_freq = getattr(getattr(self.backend, 'config', None), 'control_freq', 20)
            fraction = .5 - .5 * np.cos(np.pi * min((elapsed + 1 / control_freq) / duration, 1.))
            start, end = a['initial'][i], a['endpoints'][i]
            target = start + (end - start) * fraction if phase == 'opening' else end + (start - end) * fraction
        else:
            target = a['endpoints'][i] if phase == 'hold' else a['initial'][i]
        target = np.clip(target, a['limits'][i, 0], a['limits'][i, 1])
        self.backend.scene.set_joint_targets(a['name'], {a['joints'][i].name: float(target)})
        self.reply['status'] = 'running'

    def _advance(self, phase, now):
        self.active.update(phase=phase, phase_start=now)

    def after_step(self):
        if self.active is None:
            return
        a = self.active
        i = a['selection'][a['index']]
        now = self.backend.get_observation().sim_time
        elapsed = now - a['phase_start']
        phase = a['phase']
        duration = self.cfg[{'opening':'opening_s','hold':'hold_s','closing':'closing_s'}[phase]]
        if elapsed + 1e-9 < duration:
            return
        q = a['art'].get_qpos()
        interlocked = a['tolerances'] is not None
        if phase == 'opening':
            measurement = dict(joint=a['joints'][i].name,
                opened_position=float(q[i]), open_target=a['endpoints'][i], opened_at_s=float(now))
            a['measurements'][i] = measurement
            self.reply['measured_joints'].append(measurement)
            self._advance('hold', now)
        elif phase == 'hold':
            if interlocked and a['index'] == 0:
                if q[i] < a['endpoints'][i] - a['tolerances'][0]:
                    self.stop('failed', 'The outer joint did not open; the inner joint was not extended.')
                    return
                a['index'] = 1
                self._advance('opening', now)
            else:
                a['measurements'][i]['open_hold_s'] = float(elapsed)
                self._advance('closing', now)
        else:
            a['measurements'][i].update(closed_position=float(q[i]), closed_at_s=float(now))
            if interlocked and a['index'] == 1:
                if q[i] > a['initial'][i] + a['tolerances'][1]:
                    self.stop('failed', 'The inner joint did not retract; the outer joint was left open.')
                    return
                a['index'] = 0
                outer = a['measurements'][a['selection'][0]]
                outer['open_hold_s'] = float(now - outer['opened_at_s'])
                self._advance('closing', now)
            elif not interlocked and a['index'] + 1 < len(a['selection']):
                a['index'] += 1
                self._advance('opening', now)
            else:
                self._restore_drives(a['joints'], a['drives'])
                held = self.held_drives.get(a['name'], {})
                for joint in a['selection']:
                    held.pop(joint, None)
                self.reply.update(status='complete', completed_by='scene_demo_agent',
                    message='The requested command sequence finished; original drive properties restored.')
                self.history[a['key']] = deepcopy(self.reply)
                self.active = None

    def stop(self, status, reason):
        if self.active:
            a = self.active
            q = np.clip(a['art'].get_qpos(), a['limits'][:, 0], a['limits'][:, 1])
            # Keep temporary human actuation holding the actual stopped state.
            # Restoring zero stiffness here would release the furniture rather than stop it.
            for i in a['selection']:
                a['joints'][i].set_drive_velocity_target(0.)
            self.backend.scene.set_joint_targets(a['name'], {a['joints'][i].name: float(q[i]) for i in a['selection']})
            self.held_drives.setdefault(a['name'], {}).update(a['drives'])
            self.reply.update(status=status, reason=reason)
            self.history[a['key']] = deepcopy(self.reply)
            self.active = None

    def status(self):
        return deepcopy(self.reply)
