from task_planner.run import apply_assistance_policy, SERVER
import pytest


def test_physical_policy_filters_supplied_config_and_overrides_prompt():
    key = f"mcp_servers.{SERVER}.enabled_tools"
    approval = f"mcp_servers.{SERVER}.tools.human_help_example.approval_mode"
    original = {key: ["place_on_horizontal_surface", "human_help_example"], approval: "approve"}
    filtered, prompt = apply_assistance_policy(original, "General assistance guidance", allow_assistance=False)
    assert filtered[key] == ["place_on_horizontal_surface"]
    assert approval not in filtered
    assert len(original[key]) == 2
    assert "overrides any general assistance guidance" in prompt
    assert apply_assistance_policy(original, "original", allow_assistance=True) == (original, "original")
    with pytest.raises(ValueError):
        apply_assistance_policy(original, "", allow_assistance="false")
