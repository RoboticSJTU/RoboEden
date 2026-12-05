"""Report only perception and primary planning from original skill event records."""

import argparse
from datetime import datetime
import json
from pathlib import Path


def summarize(directory):
    receipt = json.loads((directory / "result.json").read_text())
    action = receipt["action"]
    markers = {
        "grasp_with_vertical_lift": ("target_perception", "pick_planning"),
        "place_on_horizontal_surface": ("held_geometry", "place_planning"),
    }
    perception, planning = markers[action]
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    # The controller can emit planning before it requests perception. Use
    # ordered boundaries, never sum overlapping inner timers or include motion.
    bounds = []
    for marker in (perception, planning, "trajectory_execution"):
        start = bounds[-1] + 1 if bounds else 0
        index = next((i for i in range(start, len(events)) if events[i]["phase"] == marker), None)
        if index is None:
            break
        bounds.append(index)
    clocks = [datetime.fromisoformat(events[i]["timestamp"].replace("Z", "+00:00")) for i in bounds]
    durations = [(b - a).total_seconds() for a, b in zip(clocks, clocks[1:])]
    if any(value < 0 for value in durations):
        raise ValueError("Phase clocks are not monotonic")
    return dict(action=action, action_id=receipt["action_id"], status=receipt["status"],
                perception_s=durations[0] if durations else None,
                planning_s=durations[1] if len(durations) > 1 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action_directories", nargs="+", type=Path)
    for action_directory in parser.parse_args().action_directories:
        print(json.dumps(summarize(action_directory)))
