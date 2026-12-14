"""Test the actual MCP registration, independent clock, image feedback and motion grant."""
import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
from mcp.types import TextContent

from action_skills.deadline import DeadlineDispatcher, SECONDS
from action_skills.timed_controller import timeout_views
from action_skills.server import create_server


def cameras():
    obs = SimpleNamespace(images=[SimpleNamespace(name=n, rgb=np.full((3, 4, 3), i * 71, np.uint8))
                                   for i, n in enumerate(("wrist", "external"), 1)])
    return timeout_views(SimpleNamespace(_read_observation=lambda: ("scene:1", obs, False),
                                         robot_camera_names=("wrist", "external")))


def slow_native(peer, marker):
    import ctypes
    # PyDLL intentionally keeps this Python process's GIL during the native call.
    block = ctypes.PyDLL(None).usleep
    peer.send(("ready", None))
    while True:
        job = peer.recv()
        if job is None:
            return
        _, args, _ = job
        if args.get("slow"):
            block(int(args["slow"] * 1e6))
        peer.send(("submit", None))
        if peer.recv() == "grant":
            with Path(marker).open("a") as f:
                f.write("submitted\n")
            time.sleep(args.get("execution", 0))
        peer.send(("result", [TextContent(type="text", text="finished")]))


def test_pre_submit_deadline_and_next_call(tmp_path):
    assert SECONDS == 30
    marker = tmp_path / "motion"
    deadline = DeadlineDispatcher(str(marker), cameras, seconds=.18, target=slow_native)
    server = create_server(lambda: None, deadline=deadline)
    async def scenario():
        # Warm and validate the child before measuring an artificial 180ms deadline.
        deadline.seconds = 10
        result = await server.call_tool("probe", {})
        assert result[0].text == "finished"
        marker.unlink()
        deadline.seconds = .18
        t = time.monotonic()
        reply = await server.call_tool("probe", {"slow": .55})
        assert .13 <= time.monotonic()-t < .44
        assert json.loads(reply[0].text)["status"] == "not_executed"
        assert "timed out" in json.loads(reply[0].text)["reason"]
        assert [x.text for x in reply[1:] if x.type == "text"] == [
            "Observation: final", "Camera: wrist", "Camera: external"]
        pictures = [base64.b64decode(x.data) for x in reply if x.type == "image"]
        assert len(set(pictures)) == 2 and all(p.startswith(b"\x89PNG") for p in pictures)
        await asyncio.sleep(.43)
        assert not marker.exists()  # A late native plan did not submit.
        t = time.monotonic()
        result = await server.call_tool("probe", {"execution": .4})
        assert result[0].text == "finished" and time.monotonic()-t >= .4
        assert marker.read_text() == "submitted\n"
    deadline.prepare()
    try:
        asyncio.run(scenario())
    finally:
        deadline.close()


def test_timeout_never_labels_a_partial_camera_set_as_current():
    obs = SimpleNamespace(images=[SimpleNamespace(name="wrist", rgb=np.zeros((2, 2, 3), np.uint8))])
    with pytest.raises(RuntimeError, match="every configured"):
        timeout_views(SimpleNamespace(_read_observation=lambda: ("s", obs, False),
                                      robot_camera_names=("wrist", "external")))


class ProbeController:
    """Protocol fixture: exercise real tool registration and the real submission gate, no robot."""

    def __init__(self, marker):
        self.marker = Path(marker)

    def set_phase(self, name):
        pass

    def run(self, action, request, function, **kwargs):
        plan, execute = map(float, request["target_prompt"].split(","))
        import ctypes
        ctypes.PyDLL(None).usleep(int(plan * 1e6))
        self.set_phase("trajectory_execution")
        with self.marker.open("a") as f:
            f.write("submitted\n")
        time.sleep(execute)
        return [TextContent(type="text", text=json.dumps({"status": "completed"}))]


def test_real_worker_with_registered_skill_and_immediate_followup(tmp_path):
    import os
    from functools import partial
    marker = tmp_path / "submissions"
    seconds = SECONDS if os.getenv("ROBOEDEN_TEST_REAL_DEADLINE") == "1" else .35
    factory = partial(ProbeController, marker)
    deadline = DeadlineDispatcher(factory, cameras, seconds=10)
    server = create_server(factory, deadline=deadline)
    async def action(plan, execution):
        return await server.call_tool("grasp_with_vertical_lift",
            dict(target_prompt=f"{plan},{execution}",
                 target_hints=[dict(camera_id="external", bbox_xyxy=[.1,.1,.4,.4])]))
    async def scenario():
        # Cold start/registration is accounted, but not part of this paired timing.
        assert json.loads((await action(0, 0))[0].text)["status"] == "completed"
        marker.unlink()
        deadline.seconds = seconds
        start = time.monotonic()
        reply = await action(seconds + .12, 0)
        dt = time.monotonic()-start
        assert seconds - .03 <= dt < seconds + .11
        assert json.loads(reply[0].text)["status"] == "not_executed" and not marker.exists()
        assert [b.text for b in reply[1:] if b.type == "text"] == ["Observation: final", "Camera: wrist", "Camera: external"]
        assert sum(b.type == "image" for b in reply) == 2
        start = time.monotonic()
        assert json.loads((await action(0, seconds + .14))[0].text)["status"] == "completed"
        assert time.monotonic()-start > seconds and marker.read_text() == "submitted\n"
        print(f"pre-submit limit={seconds}, timeout reply after {dt:.3f}s with both cameras; next call completed after {time.monotonic()-start:.3f}s")
    deadline.prepare()
    try:
        asyncio.run(scenario())
    finally:
        deadline.close()


def test_actual_stdio_mcp_reply_stays_usable_by_planner(tmp_path):
    import os
    import sys
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    marker = tmp_path / "wire-motion"
    entry = """
from functools import partial
import sys
from test_pre_submit_deadline import ProbeController, cameras
from action_skills.deadline import DeadlineDispatcher
from action_skills.server import create_server
factory=partial(ProbeController,sys.argv[1])
d=DeadlineDispatcher(factory,cameras,seconds=3.0)
create_server(factory,deadline=d).run(transport='stdio')
"""
    async def scenario():
        args = StdioServerParameters(command=sys.executable, args=["-c", entry, str(marker)],
                                    env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parent), *sys.path])))
        async with stdio_client(args) as (rx, tx), ClientSession(rx, tx) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert any(t.name == "grasp_with_vertical_lift" for t in tools.tools)
            inputs = dict(target_hints=[dict(camera_id="external", bbox_xyxy=[.1,.1,.4,.4])])
            result = await session.call_tool("grasp_with_vertical_lift", dict(inputs, target_prompt="3.2,0"))
            assert not result.isError and json.loads(result.content[0].text)["status"] == "not_executed"
            assert len([b for b in result.content if b.type == "image"]) == 2
            assert not marker.exists()
            again = await session.call_tool("grasp_with_vertical_lift", dict(inputs, target_prompt="0,3.1"))
            assert not again.isError and json.loads(again.content[0].text)["status"] == "completed"
            assert marker.read_text() == "submitted\n"
    asyncio.run(scenario())


def test_undispatched_timeout_is_a_known_observation_preserving_receipt(tmp_path):
    from action_skills.timed_controller import record_wait_timeout, CurrentViews
    frames = cameras()
    assert isinstance(frames, CurrentViews)
    record_wait_timeout(SimpleNamespace(log_directory=tmp_path, automatic_return_policy="after_each_manipulation"),
                        "probe", {}, frames)
    (path,) = tmp_path.glob("*/result.json")
    r = json.loads(path.read_text())
    assert r["status"] == "not_executed" and r["action_steps"] == 0 and r["executions"] == []
    assert r["command_outcome_unknown"] is False and r["final_observation_id"] == r["input_observation_id"] == "scene:1"
    assert [v["camera_id"] for v in r["final_images"]] == ["wrist", "external"]
