"""No network or Codex execution: provider and tool metadata contracts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from stages.task_development.agent_generated.task_planner.run import provider_configuration, model_catalog

class ProviderTests(unittest.TestCase):
    def test_default_unchanged(self):
        self.assertEqual(provider_configuration({}), {})

    def test_provider_has_no_key_material(self):
        config = provider_configuration({'provider': {'base_url':'http://example.test/v1/', 'api_key_env':'TEST_KEY'}})
        self.assertEqual(config['model_providers.campaign_responses.base_url'], 'http://example.test/v1')
        self.assertEqual(config['model_providers.campaign_responses.wire_api'], 'responses')
        self.assertFalse(config['model_providers.campaign_responses.requires_openai_auth'])
        self.assertEqual(config['model_providers.campaign_responses.env_key'], 'TEST_KEY')

    def test_reject_credentials_and_extra_fields(self):
        for provider in ({'base_url':'http://u:p@example.test/v1','api_key_env':'KEY'}, {'base_url':'http://example.test/v1','api_key_env':'KEY','api_key':'secret'}):
            with self.assertRaises(ValueError):
                provider_configuration({'provider':provider})

    def test_bundled_metadata_keeps_tools_direct_without_remote_catalog(self):
        raw = {'models':[{'slug':'gpt-6.2-astra','tool_mode':'code','supports_parallel_tool_calls':True}]}
        with tempfile.TemporaryDirectory() as directory, patch('stages.task_development.agent_generated.task_planner.run.subprocess.run',return_value=SimpleNamespace(stdout=json.dumps(raw))) as run:
            path = model_catalog({'model':'gpt-6.2-astra','provider':{}},Path(directory))
            model = json.loads(path.read_text())['models'][0]
            self.assertEqual(model['tool_mode'],'none')
            self.assertFalse(model['supports_parallel_tool_calls'])
            self.assertEqual(run.call_args.args[0],['codex','debug','models','--bundled'])
