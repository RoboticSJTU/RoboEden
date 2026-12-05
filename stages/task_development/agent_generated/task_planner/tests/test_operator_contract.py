import unittest
from stages.task_development.agent_generated.task_planner.operator_contract import acceptance_gate, operator_instruction

class OperatorGateTests(unittest.TestCase):
    def setUp(self):
        self.contract=dict(scene_id='pb003',operator_id='E1',source_node=1,target_node=2,instruction='Pull drawer',precondition='held',target_state='open and held')
        self.endpoint=dict(action_id='actual-action',observation_id='actual-observation',image_sha256=['actual-image-hash'])
        self.assessment=dict(scene_id='pb003',operator_id='E1',node_id=2,target_state='open and held',source='vlm',complete_target_coverage=True,verdict='pass',conditions=[dict(verdict='pass')],**self.endpoint)
    def test_pass_exact_endpoint(self):
        self.assertTrue(acceptance_gate(self.contract,self.endpoint,self.assessment)['advance'])
    def test_failed_uncertain_or_incomplete_cannot_advance(self):
        for change in [dict(verdict='fail'),dict(conditions=[dict(verdict='uncertain')]),dict(conditions=[]),dict(complete_target_coverage=False)]:
            self.assertFalse(acceptance_gate(self.contract,self.endpoint,dict(self.assessment,**change))['advance'])
    def test_wrong_operator_observation_image_rejected(self):
        for change in [dict(operator_id='E2'),dict(observation_id='stale'),dict(image_sha256=['other']),dict(source='planner')]:
            with self.assertRaises(ValueError):acceptance_gate(self.contract,self.endpoint,dict(self.assessment,**change))
    def test_whole_task_context_is_not_forwarded(self):
        text=operator_instruction(dict(self.contract,whole_task='secret global plan',next_operator='E2'))
        self.assertNotIn('secret global plan',text)
        self.assertNotIn('next_operator',text)


class CandidateResultTests(unittest.TestCase):
    def test_cli_preserves_already_normalized_candidate(self):
        from stages.task_development.agent_generated.task_planner.operator_contract import operator_candidate_result
        once = operator_candidate_result(dict(status="completed", outcome_source="planner"))
        twice = operator_candidate_result(once)
        self.assertEqual(once, twice)
        self.assertEqual(twice["status"], "awaiting_vlm_acceptance")
        self.assertFalse(twice["advance_authorized"])

    def test_stopped_execution_is_not_recovered_from_planner_status(self):
        from stages.task_development.agent_generated.task_planner.operator_contract import operator_candidate_result
        result = operator_candidate_result(dict(status="stopped", planner_status="completed", outcome_source="host"))
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(result["advance_authorized"])
