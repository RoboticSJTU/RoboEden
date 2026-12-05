"""Plan placement from cached or recorded robot observations with a saved grasp estimate."""
import argparse
import json
import os
from pathlib import Path
import shutil

from agent_generated.video_validation.planning import run_plan, symbol
from agent_generated.video_validation.recording import Recording
from action_skills.settings import HorizontalSurfacePlaceSettings
from roboeden_inference_runtime import InferenceSession
from roboeden_runtime.observation import RobotSessionClient

parser = argparse.ArgumentParser()
parser.add_argument("source", choices=["cached", "recorded"])
parser.add_argument("output")
parser.add_argument("request", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--action", default="place_on_horizontal_surface")
parser.add_argument("--function", default="action_skills.manipulation.place_on_horizontal_surface:place_on_horizontal_surface")
parser.add_argument("--request-model", default="action_skills.contracts:PlaceRequest")
parser.add_argument("--frame", type=int, default=0)
args = parser.parse_args()
info = json.loads(Path("session.json").read_text())
ipc = Path(info["ipc_directory"])
recording = Recording("scene-models/current")
if args.source == "cached":
    observation = RobotSessionClient(ipc / "bridge.sock", info["bridge_token"]).get_observation()
    recording.describe = lambda frame: {"live_observation_id": observation.extras["observation_id"]}
    recording.context = lambda frame, robot: (observation, None)


def prepare_memory(controller, recording):
    source = args.checkpoint / "memory"
    saved = json.loads((source / "scene_memory.json").read_text())
    if controller.memory.scope != saved["scope"]:
        raise ValueError("The saved held geometry uses an incompatible robot or planning configuration")
    shutil.copyfile(source / "held.npz", controller.memory.directory / "held.npz")
    controller.memory.state = saved
    controller.memory.flush()


result = run_plan(recording, args.frame, action=args.action, function=symbol(args.function),
                  request_model=symbol(args.request_model), settings_model=HorizontalSurfacePlaceSettings,
                  request=json.loads(args.request.read_text()), output=args.output,
                  prepare_memory=prepare_memory, memory_provenance=str(args.checkpoint),
                  config_path=Path(os.environ["ROBOEDEN_ROOT"]) / "libraries/config.toml",
                  inference=InferenceSession(ipc / "inference.sock", info["inference_token"]))
print(json.dumps(result))
