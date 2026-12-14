"""Render a complete per-scene Imagine review from retained evidence, without inference."""

import argparse
import base64
import json
from pathlib import Path

from roboeden.stages.task_imagination.proposal.imagination import imagined_scene
from roboeden.stages.task_imagination.proposal.observation import read_packet
from .views import render_view


def render(run):
    def load(path):
        return json.loads((run / path).read_bytes())

    scene, = load("tasks.json")
    sid = scene["scene_id"]
    views, robot, config = read_packet(run / "observations" / sid, allow_legacy=True)
    first = load(f"imagination/{sid}/response.json")
    verified = imagined_scene(first["result"], config)
    if load("errors.json") or scene["tasks"] != verified["tasks"]:
        raise ValueError("Incomplete or inconsistent task catalog")
    images = [{"name": v.camera_name, "state": v.state, "data": base64.b64encode(v.image.read_bytes()).decode()} for v in views]
    report = run / "instructions.html"
    report.write_text(render_view("imagination.html", sid=sid, images=images, robot=robot, config=config,
                                  tasks=scene["tasks"], first=first,
                                  journal=(run / "imagination" / sid / "conversation.jsonl").is_file()), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for run in parser.parse_args().runs:
        print(render(run))
