"""Planning-only skill adapter. No runtime client, session or execution receipt."""
from pathlib import Path
import importlib
import inspect
import json
import time
import numpy as np
from .recording import digest


def write(path, value):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(value, default=convert, indent=2, allow_nan=False) + '\n')


class NoRuntime:
    def __getattr__(self, name):
        raise RuntimeError('Offline planning forbids runtime access: ' + name)


class PlanCaptured(BaseException):
    """Stop at the first whole-primary submission boundary, before any execution."""


class OfflineLog:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.id = 'offline-primary-plan'

    def record(self, name, value):
        if Path(name).name != name:
            raise ValueError('Invalid diagnostic name')
        write(self.directory / (name + '.json'), value)

    def phase(self, name):
        with (self.directory / 'phases.jsonl').open('a') as stream:
            stream.write(json.dumps({'phase': name, 'monotonic_s': time.perf_counter()}) + '\n')


def run_plan(recording, frame_id, *, action, function, request_model, settings_model,
             request, output, config_path, skill_config=None, prepare_memory=None,
             memory_provenance=None, inference=None, network_source=None, network_checkpoints=None):
    """Run a trusted skill's pre-submission computation against recorded observations.

    The caller supplies the same function/request/settings classes as MCP registration.
    Memory preparation is optional, isolated, and must cite legitimate earlier recorded
    observations. This adapter is not an OS sandbox for arbitrary untrusted Python.
    """
    from action_skills.controller import SkillController
    from action_skills.settings import load_settings
    from roboeden_action_tools.timing import Timings
    directory = Path(output).resolve()
    if directory.is_relative_to(recording.bundle):
        raise ValueError('Keep validation outputs outside the immutable scene bundle')
    directory.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    result = {'status': 'input_or_planning_error'}
    skill_started = None
    controller = None
    version = None

    class OfflineController(SkillController):
        def execute_trajectory(self, commands, phases, *, final_joints, final_eef, gripper_phase=None):
            values = np.asarray(commands)
            if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
                raise ValueError('Invalid or empty planned command sequence')
            np.savez_compressed(directory / 'planned_commands.npz', commands=values,
                                final_joints=final_joints, final_eef=final_eef)
            self.log.record('primary_plan', dict(phases=phases, gripper_phase=gripper_phase))
            self.captured = dict(status='primary_plan_found', command_count=len(values), phases=phases)
            raise PlanCaptured()

        def run(self, *args, **kwargs):
            raise RuntimeError('Use run_plan; online lifecycle is not available offline')

    try:
        write(directory / 'input.json', dict(frame=recording.describe(frame_id), request=request,
            action=action, memory_provenance=memory_provenance))
        if prepare_memory is not None and not memory_provenance:
            raise ValueError('Memory preparation requires explicit observation provenance')
        controller = OfflineController(NoRuntime(),
            robot_configs=recording.root / recording.manifest['robot_configs'],
            robot_id=recording.manifest['robot_id'], camera_config=recording.manifest['camera_config'],
            config_path=Path(config_path), output=directory, observation_depth_margin_m=.1,
            skill_config=skill_config, inference=inference,
            network_source=network_source, network_checkpoints=network_checkpoints)
        controller.robot = recording.robot()
        controller.log = OfflineLog(directory)
        controller.diagnostic_directory = directory
        controller._artifact_id = controller.log.id
        controller.timing = Timings(enabled=True)
        controller.settings = load_settings(action, settings_model, Path(config_path), controller.skill_config)
        observation, _ = recording.context(frame_id, controller.robot)
        controller.observation = observation
        controller._observation_id = observation.extras['observation_id']
        controller._phase = 'offline_planning'
        controller.memory.synchronize(controller._observation_id, observation.step_index, observation.robot_base_pose_world)
        if prepare_memory:
            prepare_memory(controller, recording)
            # Re-establish current measured state after processing earlier observations.
            controller.observation, _ = recording.context(frame_id, controller.robot)
            controller._observation_id = controller.observation.extras['observation_id']
        parsed = request_model.model_validate(request)
        objects = (function, request_model, settings_model) + ((prepare_memory,) if prepare_memory else ())
        files = {f'{obj.__module__}:{obj.__name__}': digest(inspect.getsourcefile(obj)) for obj in objects}
        generated = Path(__file__).resolve().parents[1]
        source_paths = [p for area in ('action_tools/src', 'library_mcp/src', 'video_validation')
                        for p in (generated / area).rglob('*.py') if 'tests' not in p.parts]
        version = dict(entrypoints=files, source_sha256={p.relative_to(generated).as_posix(): digest(p) for p in source_paths},
            package_config_sha256=digest(config_path), skill_config_sha256=digest(controller.skill_config),
            recording_manifest_sha256=recording.identity)
        write(directory / 'version.json', version)
        skill_started = time.perf_counter()
        returned = function(controller, parsed)
        result = dict(status='no_primary_plan_captured', skill_result=returned)
    except PlanCaptured:
        result = controller.captured
    except Exception as error:
        result = dict(status='input_or_planning_error', error_type=type(error).__name__, reason=str(error))
    finally:
        end = time.perf_counter()
        result.update(execution_submissions=0, execution_wall_seconds=0,
            preparation_wall_seconds=(skill_started or end) - begin,
            skill_computation_wall_seconds=end - skill_started if skill_started else None,
            harness_wall_seconds=end - begin,
            production_non_execution_30s_status='unknown',
            scope='Offline primary planning only. No physical effects, autonomous task completion, '
                  'dynamic replay or protected-return execution. Not the full production 30 s metric.')
        if version is not None:
            changed = [name for name, expected in version['source_sha256'].items()
                       if not (generated / name).is_file() or digest(generated / name) != expected]
            result['source_changed_during_check'] = changed
            if changed:
                result['status'] = 'inconclusive_source_changed'
        if controller is not None and hasattr(controller, 'timing'):
            result['nested_diagnostics_do_not_sum'] = controller.timing.snapshot()
        write(directory / 'result.json', result)
    return result


def symbol(spec):
    module, name = spec.split(':', 1)
    return getattr(importlib.import_module(module), name)
