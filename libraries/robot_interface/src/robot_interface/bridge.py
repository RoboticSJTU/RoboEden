from copy import deepcopy
from typing import Optional
from .recording import OutputConfig, StepRecorder
from .backend import SimulatorBackend
from .control import split_command
from .types import JointPositionCommand, Observation, RobotInfo, StepResult


class SimulatorBridge:
    """Synchronous, in-process algorithm API. Not thread-safe."""
    def __init__(self, backend: SimulatorBackend, output: Optional[OutputConfig] = None, *, validate_commands: bool = True):
        self._backend = backend
        self._validate_commands = validate_commands
        self._output = output or OutputConfig()
        self._recorder = None
        self._observation_revision = 0

    @property
    def observation_revision(self) -> int:
        """Cache generation; advances before every backend reset/step attempt.

        Valid for this synchronous bridge only. Callers must not mutate the
        backend directly while caching observations against this generation.
        """
        return self._observation_revision

    @property
    def output_directory(self):
        """Actual unique run directory, or None before recording starts."""
        return None if self._recorder is None else self._recorder.run_directory

    @property
    def robot_info(self) -> RobotInfo:
        return self._backend.robot_info

    def reset(self, seed: Optional[int] = None) -> Observation:
        if self._output.enabled and self._recorder is None:
            self._recorder = StepRecorder(self._output)
        self._observation_revision += 1
        obs = self._backend.reset(seed=seed)
        if self._recorder is not None:
            self._recorder.reset(obs, self.robot_info, seed)
        return obs

    def get_observation(self) -> Observation:
        return self._backend.get_observation()

    @property
    def supports_recording_steps(self) -> bool:
        """Dense RGB-D recording always keeps the ordinary step path."""
        return not self._output.enabled and callable(getattr(self._backend, 'step_recording', None))

    def step_recording(self, command: JointPositionCommand):
        """Advance once and return RGB-only recording data, not an Observation.

        Call get_observation() at completion/interruption for current RGB-D.
        This optional backend capability does not change ordinary step().
        """
        if not self.supports_recording_steps:
            raise RuntimeError('Recording-only steps are unavailable')
        if self._validate_commands:
            split_command(command, self.robot_info)
        self._observation_revision += 1
        return self._backend.step_recording(command)

    def step(self, command: JointPositionCommand) -> StepResult:
        if self._validate_commands:
            split_command(command, self.robot_info)
        recorded_command = deepcopy(command) if self._recorder is not None else None
        self._observation_revision += 1
        result = self._backend.step(command)
        if self._recorder is not None:
            try:
                self._recorder.step(recorded_command, result)
            except Exception as exc:
                raise RuntimeError(
                    'Simulation step completed, but recording failed. '
                    'Do not retry the same step blindly; inspect get_observation().'
                ) from exc
        return result

    def close(self) -> None:
        self._backend.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
