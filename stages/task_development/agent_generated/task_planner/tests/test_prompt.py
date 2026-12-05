"""The seed needs no experience; later campaign lessons still reach the planner."""
import pytest
from stages.task_development.agent_generated.task_planner import run


def test_seed_prompt_has_basic_action_and_result_interfaces():
    prompt = run.load_prompt()
    for term in ("one tool call at a time", "after_return", "final", "completed", "stopped", "reason"):
        assert term in prompt


@pytest.mark.parametrize("experience", ["", "  \n", "A campaign-specific lesson.\n"])
def test_experience_is_appended_only_when_nonempty(tmp_path, monkeypatch, experience):
    monkeypatch.setattr(run, "__file__", str(tmp_path / "run.py"))
    (tmp_path / "prompt.md").write_text("Basic interface.\n")
    (tmp_path / "experience.md").write_text(experience)
    expected = "Basic interface." + ("\n\n" + experience.strip() if experience.strip() else "")
    assert run.load_prompt() == expected + "\n"
