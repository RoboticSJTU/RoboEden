"""Capture a grasp plan against public live or recorded RGB-D, without execution."""
import argparse
import json
import os
from pathlib import Path

from action_skills.contracts import VerticalGraspRequest
from action_skills.manipulation.grasp_with_vertical_lift import grasp_with_vertical_lift
from action_skills.settings import VerticalLiftGraspSettings
from agent_generated.video_validation.planning import run_plan
from agent_generated.video_validation.recording import Recording
from roboeden_inference_runtime import InferenceSession
from roboeden_runtime.observation import RobotSessionClient

parser = argparse.ArgumentParser()
parser.add_argument("source", choices=["cached", "recorded"])
parser.add_argument("output")
parser.add_argument("request")
parser.add_argument("--frame", type=int, default=0)
args = parser.parse_args()
info = json.loads(Path("session.json").read_text())
ipc = Path(info["ipc_directory"])
recording = Recording("scene-models/current")
if args.source == "cached":
    observation = RobotSessionClient(ipc / "bridge.sock", info["bridge_token"]).get_observation()
    recording.describe = lambda frame: {"live_observation_id": observation.extras["observation_id"]}
    recording.context = lambda frame, robot: (observation, None)
result = run_plan(recording, args.frame, action="grasp_with_vertical_lift", function=grasp_with_vertical_lift,
                  request_model=VerticalGraspRequest, settings_model=VerticalLiftGraspSettings,
                  request=json.loads(Path(args.request).read_text()), output=args.output,
                  config_path=Path(os.environ["ROBOEDEN_ROOT"]) / "libraries/config.toml",
                  inference=InferenceSession(ipc / "inference.sock", info["inference_token"]))
print(json.dumps(result))
