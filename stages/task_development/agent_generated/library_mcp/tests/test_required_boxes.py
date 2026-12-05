"""Required boxes are enforced by both MCP discovery and request validation."""
import asyncio
import pytest
from pydantic import ValidationError
from action_skills.contracts import TargetRequest, PlaceRequest
from action_skills.server import create_server

BOX = {'camera_id':'external','bbox_xyxy':(.1,.2,.4,.5)}

@pytest.mark.parametrize('values', [{}, {'target_hints':[]}])
def test_target_box_cannot_be_omitted_or_empty(values):
    with pytest.raises(ValidationError):
        TargetRequest(target_prompt='block', **values)

@pytest.mark.parametrize('values', [{}, {'destination_hints':[]}])
def test_destination_box_cannot_be_omitted_or_empty(values):
    with pytest.raises(ValidationError):
        PlaceRequest(destination='plate', **values)

def test_destination_description_is_only_a_label():
    assert PlaceRequest(destination_hints=[BOX]).destination is None

def test_mcp_discovery_requires_nonempty_boxes():
    tools = asyncio.run(create_server(lambda: None).list_tools())
    assert {tool.name for tool in tools} == {
        "grasp_with_vertical_lift", "place_on_horizontal_surface", "view_localized_target",
    }
    for tool in tools:
        name = 'destination_hints' if tool.name == 'place_on_horizontal_surface' else 'target_hints'
        assert name in tool.inputSchema['required']
        assert tool.inputSchema['properties'][name]['minItems'] == 1
