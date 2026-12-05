"""Host-only, immediately playable multi-camera trajectory evidence."""

from datetime import datetime, timezone
from pathlib import Path
import uuid

import imageio.v2 as imageio

from ._io import atomic_json


class TrajectoryRecorder:
    """Close each clip before its execution receipt returns; never command the robot."""

    def __init__(self, output, *, fps):
        self.output = Path(output)
        self.fps = float(fps)
        self.active = None

    def begin(self, observation, observation_id):
        identifier = uuid.uuid4().hex
        relative = Path("evidence/trajectories") / identifier
        directory = self.output / relative
        self.active = dict(
            directory=directory, writers={}, failed=set(),
            manifest=dict(
                schema_version=1, recording_id=identifier, status="recording",
                started_at=datetime.now(timezone.utc).isoformat(),
                start_observation_id=observation_id,
                start_step=int(observation.step_index),
                start_sim_time=float(observation.sim_time), fps=self.fps,
                cameras={}, frames=[], errors=[],
            ),
            reference=dict(recording_id=identifier, manifest=str(relative / "manifest.json")),
        )
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(directory / "manifest.json", self.active["manifest"])
        self.append(observation)

    def append(self, observation):
        if self.active is None:
            return
        state = self.active
        manifest = state["manifest"]
        manifest["frames"].append(dict(
            step=int(observation.step_index), sim_time=float(observation.sim_time)))
        for camera in observation.images:
            name = camera.name
            if name in state["failed"]:
                continue
            try:
                if name not in state["writers"]:
                    filename = f"camera_{len(manifest['cameras'])}.mp4"
                    manifest["cameras"][name] = dict(file=filename, frames=0, playable=False)
                    state["writers"][name] = imageio.get_writer(
                        str(state["directory"] / filename), fps=self.fps,
                        codec="libx264", quality=7, macro_block_size=1,
                        ffmpeg_params=["-threads", "1", "-movflags", "+faststart"],
                    )
                state["writers"][name].append_data(camera.rgb)
                manifest["cameras"][name]["frames"] += 1
            except Exception as error:
                state["failed"].add(name)
                manifest["errors"].append(f"{name}: {type(error).__name__}")

    def finish(self, receipt=None):
        if self.active is None:
            return None
        state, self.active = self.active, None
        manifest = state["manifest"]
        for name, writer in state["writers"].items():
            try:
                writer.close()
                manifest["cameras"][name]["playable"] = (
                    name not in state["failed"] and manifest["cameras"][name]["frames"] > 0)
            except Exception as error:
                manifest["errors"].append(f"{name}: {type(error).__name__}")
        manifest.update(
            status="partial" if manifest["errors"] else "finalized",
            execution_status=(receipt or {}).get("status", "interrupted"),
            completed_steps=(receipt or {}).get("completed_steps"),
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        if manifest["frames"]:
            manifest["end_step"] = manifest["frames"][-1]["step"]
        atomic_json(state["directory"] / "manifest.json", manifest)
        return dict(state["reference"], status=manifest["status"], errors=manifest["errors"])

    def close(self):
        self.finish()
