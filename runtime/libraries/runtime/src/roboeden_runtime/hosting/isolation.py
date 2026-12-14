"""Resource mounts and inference lifecycle for the skill MCP worker."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tomllib

from ..configuration import load_runtime_configuration
from ..isolation import isolated_command


def isolated_worker_command(
    repository,
    ipc_directory,
    control_output,
    *,
    token=None,
    inference_token=None,
    inference_socket=None,
    camera_config=None,
    agent_config=None,
    agent_generated=None,
    log_directory=None,
    online_repair=False,
    provider_key_env=None,
):
    root = Path(repository).resolve()
    ipc = Path(ipc_directory).resolve()
    output = Path(control_output).resolve()

    runtime = load_runtime_configuration(
        agent_config or root / "roboeden/stages/skill_learning/seed/config.toml"
    )
    application = tomllib.loads(runtime.path.read_text())["application"]
    if agent_generated is not None:
        from ..agent_workspace import application_paths

        source_roots, working_directory = application_paths(
            {"application": application}, runtime.path, Path(agent_generated).resolve(strict=True)
        )
    else:
        source_roots = [(runtime.path.parent / p).resolve(strict=True) for p in application["source_roots"]]
        working_directory = (runtime.path.parent / application["working_directory"]).resolve()
    runtime_sources = [
        root / "runtime/libraries" / name / "src"
        for name in (
            "runtime",
            "robot_interface",
            "robot",
            "pointcloud",
            "grasping",
            "inference_runtime",
            "simulator_bridge",
            "sapien",
        )
    ]
    reads = [
        *source_roots,
        *runtime_sources,
        runtime.path,
        Path(sys.prefix),
        runtime.robot_dir,
        runtime.package_config,
        root / "runtime/third_party/vamp",
    ]
    robot_settings=tomllib.loads(runtime.path.read_text())["robot"]
    if "selection" in robot_settings:
        reads.append((runtime.path.parent/robot_settings["selection"]).resolve(strict=True))
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(("CUDA_", "NVIDIA_", "VK_", "SAPIEN", "ROBOEDEN_"))
    }
    environment.pop(os.getenv("ROBOEDEN_PROVIDER_KEY_NAME", "ROBOEDEN_API_KEY"), None)
    environment.pop("ROBOEDEN_API_KEY", None)
    environment.pop("ROBOEDEN_PROVIDER_URL", None)
    if online_repair:
        environment.pop("ROBOEDEN_ACTION_GATE", None)
        # A provider key can use one of the otherwise inherited prefixes.
        environment.pop(provider_key_env, None)
        environment["ROBOEDEN_REPAIR_APPLICATION"] = application["module"]
    if token is not None:
        environment["ROBOEDEN_BRIDGE_TOKEN"] = token
    if inference_token is not None:
        environment["ROBOEDEN_INFERENCE_TOKEN"] = inference_token
    environment.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(map(str, [*source_roots, *runtime_sources])),
    )

    logs = (
        Path(log_directory).resolve() if log_directory is not None else output / "logs"
    )
    logs.mkdir(parents=True, exist_ok=True)
    writes = [ipc, output]
    if not logs.is_relative_to(output):
        writes.append(logs)
    argv = [
        sys.executable,
        "-m",
        "roboeden_runtime.hosting.repair_worker" if online_repair else application["module"],
        "--socket",
        str(ipc / "bridge.sock"),
        "--inference-socket",
        str(inference_socket or ipc / "inference.sock"),
        "--agent-config",
        str(runtime.path),
        "--output",
        str(output),
        "--log-dir",
        str(logs),
    ]
    if camera_config is not None:
        argv.extend(["--camera-config", str(camera_config)])
    return isolated_command(
        argv,
        reads=reads,
        writes=writes,
        cwd=working_directory,
        environment=environment,
    )


@contextmanager
def shared_inference(
    repository, ipc_directory, evidence, *, camera_config=None, agent_config=None,
    private_grasping=False,
):
    """Host-side model lifecycle; the skill sees only its gateway socket."""
    from roboeden_inference_runtime import connect_or_start, InferenceGateway

    root = Path(repository).resolve()

    runtime = load_runtime_configuration(
        agent_config or root / "roboeden/stages/skill_learning/seed/config.toml"
    )
    grasping_options = runtime.grasping_options()
    if camera_config is not None:
        grasping_options["camera_config"] = str(camera_config)
    clients = {}
    try:
        # Evaluation deployments copy robot configuration per run. Do not leave a
        # permanent model worker for every such unique robot-directory identity.
        clients["grasping"] = connect_or_start(
            "grasping", options=grasping_options,
            directory=Path(ipc_directory)/"grasping" if private_grasping else None,
        )
        evidence["before"] = {name: client.status() for name, client in clients.items()}
        with InferenceGateway(
            Path(ipc_directory) / "inference.sock",
            grasping=clients["grasping"]
        ) as gateway:
            yield gateway
        # End-of-run diagnostics must not discard already recorded action evidence.
        evidence["after"] = {}
        for name, client in clients.items():
            try:
                evidence["after"][name] = client.status()
            except Exception as error:
                evidence["after"][name] = dict(
                    status="unavailable", error=f"{type(error).__name__}: {error}"
                )
    finally:
        if private_grasping and "grasping" in clients:
            try:
                evidence["private_grasping_stopped"] = clients["grasping"].stop()
            except Exception as error:
                evidence["private_grasping_stop_error"] = str(error)
        for client in clients.values():
            client.close_client()
