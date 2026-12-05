"""Data-only capture endpoint: whole trajectories and a synchronized frame stream.

The privileged host owns RobotSession. Only configured sensors and measured robot
state cross the wire; no reset, raw step, scene handle or private help operation.
A recorder acknowledges each frame before the next command. Disconnects stop
further dispatch, not physical emergency braking (the backend owns that).
"""
import socket
import numpy as np
from robot_interface import RobotInfo
from .observation import observation_payload, decode_observation
from .robot_session import RobotSession
from .wire import send_message, receive_message


HOST_CHANGED = 'CaptureHostChanged'


class CaptureHostChangedError(RuntimeError):
    """A new simulated world cannot continue an old capture."""


def probe_capture_endpoint(socket_path, *, timeout=1):
    """Verify the listener and read its instance without fetching frames or moving."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(socket_path))
        send_message(connection, {'operation': 'probe'})
        result = receive_message(connection)
    if not result.get('ok'):
        raise RuntimeError('Capture endpoint rejected the readiness probe')
    return result.get('host_instance')


class CaptureSessionClient:
    def __init__(self, socket_path, *, on_step=None, timeout=120, host_instance=None):
        self.socket_path = str(socket_path)
        self.on_step = on_step
        self.timeout = timeout
        self._step = None
        self._host_instance = host_instance

    def _connect(self):
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.timeout)
        try:
            connection.connect(self.socket_path)
        except BaseException:
            connection.close()
            raise
        return connection

    def _request(self, operation, **data):
        if self._host_instance is not None:
            data['host_instance'] = self._host_instance
        return dict(operation=operation, **data)

    def _check_instance(self, result):
        if result.get('error') == HOST_CHANGED or (result.get('ok') and
                self._host_instance is not None and result.get('host_instance') != self._host_instance):
            raise CaptureHostChangedError('Capture host restarted; preserve evidence and start a fresh capture run. Do not replay.')

    def get_observation(self):
        with self._connect() as connection:
            send_message(connection, self._request('get_observation'))
            result = receive_message(connection)
        self._check_instance(result)
        if not result.get('ok'):
            raise RuntimeError('Capture endpoint rejected observation request')
        self._host_instance = result.get('host_instance')
        obs = decode_observation(result['observation'])
        self._step = obs.step_index
        info = result['robot_info']
        return obs, RobotInfo(tuple(info['joint_names']), np.asarray(info['joint_position_limits']), info['control_dt'])

    def execute_trajectory(self, positions):
        if self._step is None:
            raise RuntimeError('Read a fresh observation before submitting motion')
        with self._connect() as connection:
            send_message(connection, self._request('execute_trajectory', positions=np.asarray(positions, dtype=float).tolist(), expected_step=self._step))
            while True:
                result = receive_message(connection)
                self._check_instance(result)
                if not result.get('ok'):
                    raise RuntimeError(result.get('error', 'Capture request rejected'))
                if result.get('event') != 'frame':
                    observation = decode_observation(result.pop('observation'))
                    self._step = observation.step_index
                    return dict(result['execution'], observation=observation)
                observation = decode_observation(result['observation'])
                self._step = observation.step_index
                try:
                    if self.on_step is not None:
                        self.on_step(observation)
                except BaseException:
                    send_message(connection, {'continue': False})
                    raise
                send_message(connection, {'continue': True})


class CaptureSessionHost:
    """Serve one controller at a time on a permission-restricted Unix listener."""
    def __init__(self, bridge, initial_observation, robot_info, camera_names, *,
                 check_expected_step=True, host_instance=None):
        self.host_instance = host_instance
        self.check_expected_step = check_expected_step
        self.camera_names = tuple(camera_names)
        self.info = dict(joint_names=list(robot_info.joint_names), joint_position_limits=np.asarray(robot_info.joint_position_limits).tolist(), control_dt=float(robot_info.control_dt))
        self.session = RobotSession(bridge, initial_observation=initial_observation)

    def handle(self, connection):
        stopped = False

        def reply(**data):
            if self.host_instance is not None:
                data['host_instance'] = self.host_instance
            send_message(connection, data)
        def record(observation):
            nonlocal stopped
            try:
                reply(ok=True, event='frame', observation=observation_payload(observation, self.camera_names, binary=True))
                ack = receive_message(connection)
                if ack != {'continue': True}:
                    stopped = True
            except Exception:
                stopped = True
                raise
        try:
            request = receive_message(connection)
            operation = request.get('operation')
            supplied_instance = request.pop('host_instance', None)
            if operation == 'probe' and set(request) == {'operation'} and supplied_instance is None:
                reply(ok=True)
                return
            if (supplied_instance != self.host_instance and
                    (supplied_instance is not None or operation == 'execute_trajectory')):
                reply(ok=False, error=HOST_CHANGED)
                return
            if operation == 'get_observation' and set(request) == {'operation'}:
                reply(ok=True, robot_info=self.info, observation=observation_payload(self.session.get_observation(), self.camera_names, binary=True))
            elif operation == 'execute_trajectory' and set(request) == {'operation', 'positions', 'expected_step'}:
                if self.check_expected_step and request['expected_step'] != self.session.get_observation().step_index:
                    raise ValueError('Stale observation; observe and replan, do not replay')
                # This host is single-threaded; callbacks cannot race another execution.
                self.session._on_step = record
                receipt = self.session.execute_trajectory(request['positions'], stop_requested=lambda: stopped)
                observation = receipt.pop('observation')
                reply(ok=True, execution=receipt, observation=observation_payload(observation, self.camera_names, binary=True))
            else:
                raise ValueError('Unsupported capture operation')
        except (ConnectionError, BrokenPipeError, TimeoutError):
            pass  # Outcome may be partial; never replay on reconnect.
        except Exception as error:
            # No traceback, private path, object or backend message leaves the host.
            try:
                reply(ok=False, error=type(error).__name__)
            except OSError:
                pass  # A closed peer cannot receive the sanitized error.
        finally:
            self.session._on_step = None
