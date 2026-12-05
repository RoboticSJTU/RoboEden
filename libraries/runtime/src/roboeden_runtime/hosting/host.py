"""Serve a simulation scene and cached observations until the host is stopped."""

import argparse
from contextlib import ExitStack
from functools import partial
import os
from pathlib import Path
import secrets
import signal
import tempfile
import time
import tomllib

from .._io import atomic_json
from ..bridge import ObservationBridgeHost
from ..configuration import load_runtime_configuration
from ..observation import observation_payload
from ..process import host_lifecycle, identity, RunCancelled
from ..robot_session import RobotSession
from ..trajectory_recording import TrajectoryRecorder
from .session import default_session_file, exclusive, read_session, write_private


def serve(args, *, prepared_scene=None, should_finish=None, stop_requested=None):
    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"Host output already exists: {output}. Reuse the ready host or use a fresh output; "
                              "keep startup logs outside the host output directory.") from error
    control, evidence = output / "control", output / "evidence"
    control.mkdir()
    evidence.mkdir()
    logs = args.log_dir.expanduser().resolve() if args.log_dir else control / "logs"
    inference_status = {}
    frames = 0
    host = None
    metadata = dict(
        status="starting",
        owner=identity(),
        session_file=str(args.session_file),
        control_output=str(control),
        log_directory=str(logs),
        backend="simulation",
    )

    def startup_phase(phase):
        metadata["startup_phase"] = phase
        atomic_json(output / "host.json", metadata)
        print(f"Starting simulation host: {phase}", flush=True)

    def save_rgb(observation, label):
        paths = {}
        for camera in observation.images:
            path = evidence / f"{label}_{camera.name}.png"
            Image.fromarray(camera.rgb).save(path)
            paths[camera.name] = str(path)
        return paths

    try:
        startup_phase("validating scene and robot configuration")
        logs.mkdir(parents=True, exist_ok=True)
        runtime = load_runtime_configuration(args.agent_config)
        workspace = getattr(args, "agent_generated", None)
        if workspace is not None:
            from ..agent_workspace import validate_binding

            validate_binding(runtime.path, workspace)
        simulation = tomllib.loads(runtime.path.read_text()).get('simulation', {})
        scene_package = args.scene_package
        if scene_package is None and prepared_scene is None:
            scene_package = runtime.path.parent / simulation["scene_package"]
        startup_phase("loading simulation dependencies and scene assets")
        import imageio.v2 as imageio
        import importlib
        from PIL import Image
        from roboeden_simulator_bridge import SimulatorBridge, PhysicsBackend, PhysicsConfig

        from .isolation import shared_inference
        from .scene import setup
        from .checkpoint import Checkpoints, CheckpointHost, resource_binding

        definition, configure_scene, scene_metadata = prepared_scene or setup(scene_package, runtime)
        binding = resource_binding(runtime, scene_metadata["scene_package"])
        metadata["scene"] = scene_metadata
        startup_phase("initializing physics and cameras")
        backend = PhysicsBackend(
            PhysicsConfig(
                robot_dir=str(runtime.robot_dir),
                camera_config=runtime.camera_config,
                cameras=tuple(scene_metadata["robot_camera_names"]),
                physics_freq=definition.config.physics_hz,
                default_scene=False,
                max_episode_steps=None,
                recording_rgb=simulation.get('recording_rgb', 'auto'),
                gripper_close_force_n=simulation.get('gripper_close_force_n'),
            ),
            scene_definition=definition,
            scene_setup=configure_scene,
        )
        with (
            host_lifecycle(output),
            SimulatorBridge(backend) as bridge,
            ExitStack() as resources,
        ):
            observation = bridge.reset(seed=getattr(args,"seed",0))
            if getattr(args,"settle_seconds",0):
                from robot_interface import JointPositionCommand
                import numpy as np
                backend.scene.step_simulation(round(args.settle_seconds*backend.config.physics_freq))
                observation=bridge.step(JointPositionCommand(np.r_[observation.robot_state.joint_positions,observation.robot_state.gripper_position])).observation
            metadata["initial_recording_rgb"] = backend.prepare_recording_rgb()
            metadata["initial_images"] = save_rgb(observation, "initial")
            # Evaluation stays host-only for recording and development evidence.
            metadata["public_cameras"] = [
                name for name in metadata["initial_images"]
                if name in scene_metadata["robot_camera_names"]
            ]
            video = resources.enter_context(
                imageio.get_writer(
                    str(evidence / "recording.mp4"),
                    fps=10,
                    codec="libx264",
                    quality=7,
                    macro_block_size=1,
                )
            )
            trajectory_recorder = TrajectoryRecorder(
                output, fps=1.0 / backend.robot_info.control_dt)
            resources.callback(trajectory_recorder.close)
            metadata["trajectory_recordings"] = "evidence/trajectories"

            last_preview = 0.0

            def record(observation, *, force=False):
                nonlocal frames, last_preview
                trajectory_recorder.append(observation)
                if force or observation.step_index % 2 == 0:
                    camera = next(
                        (c for c in observation.images if c.name == "evaluation"),
                        observation.images[0],
                    )
                    video.append_data(camera.rgb)
                    frames += 1
                    now = time.monotonic()
                    if getattr(args, "live_preview", False) and (force or now - last_preview >= .16):
                        last_preview = now
                        preview = Image.fromarray(camera.rgb)
                        preview.thumbnail((800, 600))
                        temporary = evidence / ".live.jpg"
                        preview.save(temporary, quality=76)
                        temporary.replace(evidence / "live.jpg")

            ipc = Path(
                resources.enter_context(
                    tempfile.TemporaryDirectory(prefix="re-skills-")
                )
            )
            startup_phase("connecting inference services")
            gateway = resources.enter_context(
                shared_inference(
                    args.repository, ipc, inference_status, agent_config=runtime.path,
                    private_grasping=getattr(args,"private_grasping",False),
                )
            )
            token = secrets.token_urlsafe(32)
            application=tomllib.loads(runtime.path.read_text()).get('application',{})
            factory_path=application.get('assistance_factory')
            assistance={}
            if factory_path:
                module,name=factory_path.split(':',1)
                factory=getattr(importlib.import_module(module),name)
                assistance=factory(backend,definition,evidence,save_rgb,record)
            session = RobotSession(
                bridge, initial_observation=observation, on_step=record,
                assistance=assistance, stop_requested=stop_requested,
                recording_only_steps=True,
            )
            host = ObservationBridgeHost(
                session,
                ipc / "bridge.sock",
                token=token,
                camera_names=metadata["public_cameras"],
                project_observation=partial(observation_payload, binary=True),
                trajectory_recorder=trajectory_recorder,
            )
            resources.callback(host.close)
            checkpoint_ipc = Path(resources.enter_context(
                tempfile.TemporaryDirectory(prefix="re-checkpoint-")))
            checkpoints = Checkpoints(backend, session, host, output, binding=binding)
            checkpoint_host = CheckpointHost(checkpoints, checkpoint_ipc / "control.sock")
            resources.callback(checkpoint_host.close)
            startup_phase("preparing the initial checkpoint")
            if args.resume_checkpoint:
                metadata["initialization_kind"] = "checkpoint_restore"
                metadata["checkpoint_restore"] = checkpoints.import_snapshot(args.resume_checkpoint)
                metadata["assembly_images"] = metadata["initial_images"]
                metadata["initial_images"] = save_rgb(session.get_observation(), "resumed")
            else:
                metadata["initial_checkpoint"] = checkpoints.save("C0")
            record(session.get_observation(), force=True)
            write_private(
                args.session_file,
                dict(
                    schema_version=1,
                    owner=metadata["owner"],
                    repository=str(args.repository.resolve()),
                    agent_config=str(runtime.path),
                    **({"agent_generated": str(Path(workspace).resolve())} if workspace else {}),
                    ipc_directory=str(ipc),
                    control_output=str(control),
                    log_directory=str(logs),
                    bridge_token=token,
                    checkpoint_socket=str(checkpoint_ipc / "control.sock"),
                    inference_token=gateway.token,
                    **({"action_gate":str(args.action_gate)} if getattr(args,"action_gate",None) else {}),
                ),
            )
            if getattr(args,"task_control",None):metadata["task_control"]=args.task_control
            metadata["status"] = "ready"
            metadata.pop("startup_phase", None)
            atomic_json(output / "host.json", metadata)
            print(
                f"Ready: {args.session_file} (simulation; waiting for action calls)",
                flush=True,
            )
            try:
                while True:
                    host.poll()
                    checkpoint_host.poll()
                    if should_finish is not None and should_finish():
                        metadata["status"]="completed"
                        break
            finally:
                args.session_file.unlink(missing_ok=True)
                metadata["final_images"] = save_rgb(session.get_observation(), "final")
                record(session.get_observation(), force=True)
    except RunCancelled:
        metadata["status"] = "stopped"
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        args.session_file.unlink(missing_ok=True)
        metadata.update(
            applied_steps=host.applied_steps if host else 0, video_frames=frames
        )
        atomic_json(output / "host.json", metadata)
        atomic_json(output / "inference.json", inference_status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", type=Path, default=__import__("roboeden_runtime.paths", fromlist=["repository_root"]).repository_root()
    )
    parser.add_argument("--agent-config", type=Path)
    parser.add_argument("--scene-package", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--log-dir", type=Path, help="Action logs; defaults to <output>/control/logs"
    )
    parser.add_argument("--session-file", type=Path, default=default_session_file())
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Developer only: restore a trusted checkpoint from an identical build")
    args = parser.parse_args()
    args.session_file = args.session_file.expanduser().resolve()
    if args.stop:
        data = read_session(args.session_file)
        os.kill(data["owner"]["pid"], signal.SIGTERM)
        print("Stop requested for the simulation host.")
        return
    if args.output is None:
        parser.error("--output is required when starting a host")
    workspace = os.environ.get("ROBOEDEN_AGENT_GENERATED")
    if workspace:
        from ..agent_workspace import validate_binding

        args.agent_generated = Path(workspace).resolve()
        run = args.agent_generated.parent
        args.agent_config = args.agent_config or run / "agent_config.toml"
        try:
            if not args.agent_config.expanduser().resolve().is_relative_to(run):
                raise ValueError("Use a runtime configuration inside the development run")
            validate_binding(args.agent_config.expanduser(), workspace)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
    else:
        args.agent_config = (
            args.agent_config or args.repository / "stages/task_development/agent_generated/config.toml"
        )
    with exclusive(
        args.session_file.with_suffix(".lock"), "A host already owns this session file."
    ):
        serve(args)


if __name__ == "__main__":
    main()
