"""An API rejection is only receipt-free when the host independently corroborates it."""

import pytest

from roboeden.stages.skill_learning.practice import controller_calls as binding
from roboeden.stages.skill_learning.edge_io import write_atomic


def test_proven_precontroller_call_never_receives_a_motion_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(binding, "planner_closed", lambda *_: True)
    ticket = {"lane": "drawer", "lease": "abc"}
    write_atomic(tmp_path / "gpu/replays/abc.json", dict(ticket=ticket, replay="replay",
                 started_at=1, finished_at=5, status="ended", terminal_file_present=True))
    write_atomic(tmp_path / "gpu/phases/abc.json", dict(ticket=ticket, status="ended", before=[]))
    error = dict(id="reject", server="roboeden-skills", tool="place_in_open_drawer", status="failed",
                 arguments={"floor_hints": [], "preferred_center_hint": {}}, startedAtMs=1200, completedAtMs=1203,
                 result={"content":[{"type":"text","text":"Error executing tool place_in_open_drawer: Choose one drawer hint format per call"}]})
    ok = dict(id="place", server="roboeden-skills", tool="place_in_open_drawer", status="completed",
              startedAtMs=2000, completedAtMs=4000)
    rec = dict(action=ok["tool"], started_at="1970-01-01T00:00:02.100+00:00", finished_at="1970-01-01T00:00:03+00:00")
    logs = tmp_path / "host/control/logs"
    write_atomic(logs / "receipt/result.json", rec)
    def run(calls):
        return binding.bind(tmp_path, tmp_path, dict(task="drawer", l5_epoch=0),
                            dict(replay="replay", receipts=["receipt"]), calls)
    physical, keys, skipped = run([error, ok])
    assert physical == [ok] and keys == ["receipt"] and skipped[0]["planner_call"] == 1
    with pytest.raises(ValueError):
        run([dict(error, arguments={}), ok])
    with pytest.raises(ValueError):
        run([dict(error, completedAtMs=2500), ok])
    (logs / "unfinished").mkdir()
    with pytest.raises(ValueError, match="Unaccounted"):
        run([error, ok])
