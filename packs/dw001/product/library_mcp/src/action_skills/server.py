"""MCP entry points for observation-driven robot manipulation."""

import argparse
import os
from pathlib import Path
import threading
from mcp.server.fastmcp import FastMCP
from roboeden_runtime.observation import RobotSessionClient


def registry(server_type, controller_factory):
    server = server_type(
        "roboeden-skills",
        instructions=(
            "Choose a manipulation or camera-motion action using its documented working range. "
            "Skills require nonempty target or destination boxes in current cached images. "
            "Descriptions label the boxed target; localization uses RGB-D geometry. "
            "Action settings and log locations are host/developer controlled, not tool inputs. "
            "Results contain text status and phase-labeled robot RGB: before_return then after_return "
            "when automatic return is attempted; otherwise final only. Use the last group for current boxes. "
            "Planning timeout means no trajectory was submitted. Use all current final camera images "
            "to choose the next action. Execution after submission is not timed. "
            "Completed means action execution ended, not task success. "
            "Manipulation trajectories follow the host automatic-return policy; explicit boundaries may retain intermediate poses. "
            "The return preserves the gripper and accounts for an estimated payload. "
            "Partial calls may already have changed the robot or scene."
        ),
    )
    lock = threading.Lock()
    controller = None

    def active():
        nonlocal controller
        if controller is None:
            controller = controller_factory()
        return controller

    from .active_perception.tools import register_tools as active_perception_tools
    from .manipulation.tools import register_tools as manipulation_tools

    active_perception_tools(server, active, lock)
    manipulation_tools(server, active, lock)

    return server


def create_server(controller_factory, *, deadline=None):
    from roboeden_runtime.action_gate import limited_server
    if controller_factory is None:
        def controller_factory():
            raise RuntimeError("Offline registry has no controller")
    if deadline is None:
        from .deadline import DeadlineDispatcher
        from .timed_controller import record_wait_timeout, timeout_views
        from functools import lru_cache
        # Offline registry inspection supplies no live controller factory.
        if controller_factory is None:
            def controller_factory():
                raise RuntimeError("Registry inspection has no robot controller")
        observer = lru_cache(maxsize=1)(controller_factory)
        deadline = DeadlineDispatcher(
            controller_factory, lambda: timeout_views(observer()),
            on_wait_timeout=lambda name, args, views: record_wait_timeout(observer(), name, args, views),
        )

    class Server(FastMCP):
        def run(self, *args, **kwargs):
            deadline.prepare()
            try:
                return super().run(*args, **kwargs)
            finally:
                deadline.close()

        async def call_tool(self, name, arguments):
            return await deadline.call(name, arguments)

    server = registry(limited_server(Server), controller_factory)
    server.deadline = deadline
    return server


def host_controller(args):
    from roboeden_runtime.configuration import load_runtime_configuration
    from roboeden_inference_runtime import InferenceSession

    runtime = load_runtime_configuration(args.agent_config)
    token, inference_token = (
        os.environ.get("ROBOEDEN_BRIDGE_TOKEN"),
        os.environ.get("ROBOEDEN_INFERENCE_TOKEN"),
    )
    if not token or not inference_token:
        parser.error("Host must provide bridge and inference tokens")
    inference = InferenceSession(args.inference_socket, inference_token)
    client = RobotSessionClient(args.socket, token)

    from .controller import SkillController

    return SkillController(
        client,
        automatic_return_policy=os.environ.get("ROBOEDEN_RETURN_POLICY"),
        robot_configs=runtime.robot_configs,
        robot_id=runtime.robot_id,
        config_path=runtime.package_config,
        output=args.output,
        log_directory=args.log_dir,
        observation_depth_margin_m=runtime.observation_depth_margin_m,
        inference=inference,
        camera_config=args.camera_config or runtime.camera_config,
        network_source=runtime.network_source,
        network_checkpoints=runtime.network_checkpoints,
        debug=args.diagnostics,
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--inference-socket", required=True)
    parser.add_argument("--agent-config", type=Path, required=True)
    parser.add_argument("--camera-config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    from functools import partial
    server = create_server(partial(host_controller, args))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
