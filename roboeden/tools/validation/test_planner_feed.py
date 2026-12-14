"""Recorded event ordering without a model, GPU or control commands."""

import json
from pathlib import Path
import pytest

from roboeden.cli.planner_feed import projection, media


def test_live_pairing_and_media_scope(tmp_path):
    task = tmp_path / "task"
    for sub in ["initial", "images"]:
        (task / sub).mkdir(parents=True, exist_ok=True)
    cams = ["wrist", "external"]
    initial = {c: str(task / "initial" / f"camera-{c}.png") for c in cams}
    for p in initial.values():
        Path(p).write_bytes(b"fixture")
    (task / "input.json").write_text(json.dumps({"images": initial}))
    events = task / "events.jsonl"

    def row(method, num, args, blocks=None):
        return (
            json.dumps(
                {
                    "method": method,
                    "params": {
                        "item": {
                            "id": str(num),
                            "server": "roboeden-skills",
                            "type": "mcpToolCall",
                            "tool": "run_online_skill",
                            "status": "inProgress" if blocks is None else "completed",
                            "arguments": args,
                            "result": None if blocks is None else {"content": blocks},
                        }
                    },
                }
            )
            + "\n"
        )

    first = {
        "name": "look",
        "arguments": {
            "target_hints": [
                {"camera_id": "external", "bbox_xyxy": [0.1, 0.2, 0.6, 0.7]}
            ]
        },
    }
    events.write_text(row("item/started", 1, first))
    old = projection(task)["calls"][0]
    assert old["before"]["external"]["source"] == "Initial input" and old["boxes"] == [
        dict(camera="external", label="target_hints", xyxy=[0.1, 0.2, 0.6, 0.7])
    ]
    assert old["status"] == "dispatched" and old["after"] == {}
    returned = "f" * 20 + ".jpg"
    (task / "images" / returned).write_bytes(b"returned")
    with events.open("a") as w:
        w.write(
            row(
                "item/completed",
                1,
                first,
                [
                    {"type": "text", "text": "Camera: wrist"},
                    {"type": "image", "path": str(task / "images" / returned)},
                ],
            )
        )
        pending = row("item/started", 2, {})
        w.write(pending[:10])
    assert len(projection(task)["calls"]) == 1
    with events.open("a") as w:
        w.write(pending[10:])
    one, two = projection(task)["calls"]
    assert one["before"] == old["before"] and one["after"]["wrist"]["media"] == returned
    assert (
        two["before"]["wrist"] == one["after"]["wrist"]
        and two["before"]["external"] == old["before"]["external"]
        and two["boxes"] == []
    )
    assert media(task, returned).read_bytes() == b"returned"
    with pytest.raises(FileNotFoundError):
        media(task, "../input.json")
    (task / "images" / returned).unlink()
    (task / "images" / returned).symlink_to(task / "input.json")
    with pytest.raises(FileNotFoundError):
        media(task, returned)


def test_reject_invalid_and_unbound_boxes():
    from roboeden.cli.planner_feed import hint_boxes

    bad = [
        None,
        [0, 0, 2, 3],
        [1, 1, 0.3, 0.2],
        [0, 0, float("nan"), 0.4],
        [True, 0, 1, 1],
    ]
    for box in bad:
        assert (
            hint_boxes({"target_hints": [{"camera_id": "wrist", "bbox_xyxy": box}]})
            == []
        )
    assert not hint_boxes({"bbox_xyxy": [0, 0, 1, 1]})


def test_wrapped_codex_inline_base64_images(tmp_path):
    import base64
    from roboeden.cli.planner_feed import media_content

    task = tmp_path / "task"
    (task / "initial").mkdir(parents=True, exist_ok=True)
    initial = {}
    for c in ["wrist", "external"]:
        p = task / "initial" / f"camera-{c}.png"
        p.write_bytes(b"init-" + c.encode())
        initial[c] = str(p)
    (task / "input.json").write_text(json.dumps({"images": initial}))

    w_bytes = b"\x89PNG-wrist-after"
    e_bytes = b"\x89PNG-ext-after"
    inner = {
        "content": [
            {"type": "text", "text": '{"status": "completed"}'},
            {"type": "text", "text": "Observation: after_return"},
            {"type": "text", "text": "Camera: wrist"},
            {"type": "image", "mimeType": "image/png", "data": base64.b64encode(w_bytes).decode()},
            {"type": "text", "text": "Camera: external"},
            {"type": "image", "mimeType": "image/png", "data": base64.b64encode(e_bytes).decode()},
        ]
    }
    ev = {
        "method": "item/completed",
        "params": {
            "item": {
                "id": "call-1",
                "server": "roboeden-skills",
                "type": "mcpToolCall",
                "tool": "grasp_with_vertical_lift",
                "status": "completed",
                "arguments": {},
                "result": {"content": [{"type": "text", "text": json.dumps(inner)}]},
            }
        },
    }
    (task / "events.jsonl").write_text(json.dumps(ev) + "\n")
    proj = projection(task)
    call = proj["calls"][0]
    assert call["receipt"] == "completed"
    assert call["after"]["wrist"]["media"].startswith("inline-")
    assert call["after"]["external"]["media"].startswith("inline-")
    assert media_content(task, call["after"]["wrist"]["media"]) == (w_bytes, "image/png")
    assert media_content(task, call["after"]["external"]["media"]) == (e_bytes, "image/png")
