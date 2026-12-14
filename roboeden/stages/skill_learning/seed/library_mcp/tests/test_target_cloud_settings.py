"""Per-skill target-cloud defaults and call overrides without robot execution."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pydantic import ValidationError

from action_skills.controller import SkillController
from action_skills.settings import LocalizedTargetViewSettings, VerticalLiftGraspSettings, load_settings


ROOT = Path(__file__).resolve().parents[6]


def test_skill_config_override_and_shared_fallback(tmp_path):
    config = tmp_path/"skills.toml"
    config.write_text("[view_localized_target]\ntarget_cloud_radius_m=0.015\ntarget_cloud_max_isolated_points=16\n")
    settings = load_settings("view_localized_target", LocalizedTargetViewSettings,
                             ROOT/"runtime/libraries/config.toml", config)
    assert settings.target_cloud_radius_m == .015
    assert settings.target_cloud_max_isolated_points == 16
    grasp = load_settings("grasp_with_vertical_lift", VerticalLiftGraspSettings,
                          ROOT/"runtime/libraries/config.toml")
    assert grasp.target_cloud_radius_m is None
    assert grasp.target_cloud_max_isolated_points is None


@pytest.mark.parametrize("values", [dict(target_cloud_radius_m=-.01),
                                   dict(target_cloud_radius_m=True),
                                   dict(target_cloud_radius_m=float("inf")),
                                   dict(target_cloud_max_isolated_points=1.5),
                                   dict(target_cloud_max_isolated_points=True),
                                   dict(target_cloud_max_isolated_points=-1)])
def test_bad_skill_options_fail_validation(values):
    with pytest.raises(ValidationError):
        LocalizedTargetViewSettings(**values)


def test_controller_call_overrides_skill_defaults(tmp_path):
    controller = SkillController(None, robot_configs=ROOT/"runtime/resources/robots", robot_id="unused",
                                 config_path=ROOT/"runtime/libraries/config.toml", output=tmp_path,
                                 observation_depth_margin_m=0)
    controller.settings = LocalizedTargetViewSettings(target_cloud_radius_m=.015,
                                                      target_cloud_max_isolated_points=16)
    controller._phase = "test"
    controller.set_phase = Mock()
    controller.capture_views = Mock()
    controller.memory = Mock()
    controller.log = Mock()
    controller.timing = Mock()
    controller.diagnostic_directory = None
    controller.observation = SimpleNamespace(step_index=0)
    snapshot = SimpleNamespace(observation_id="test:0")
    request = SimpleNamespace(target_prompt="mug", target_hints=[])
    with patch("roboeden_action_tools.box_perception.acquire_target",
               return_value=(snapshot, {}, np.empty((0, 3)), None, {})) as acquire:
        controller.acquire_target(request)
        assert acquire.call_args.kwargs["target_radius_m"] == .015
        assert acquire.call_args.kwargs["max_isolated_points"] == 16
        controller.acquire_target(request, target_radius_m=0, max_isolated_points=4)
        assert acquire.call_args.kwargs["target_radius_m"] == 0
        assert acquire.call_args.kwargs["max_isolated_points"] == 4
        assert acquire.call_args.kwargs["config_path"] == ROOT/"runtime/libraries/config.toml"
