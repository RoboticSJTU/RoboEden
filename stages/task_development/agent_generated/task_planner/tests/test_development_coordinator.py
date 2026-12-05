import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from stages.task_development.agent_generated.task_planner.development_coordinator import run_development

class DevelopmentTests(unittest.TestCase):
 def trial(self,mode):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);file=root/'actual.png';file.write_bytes(b'actual fixture');digest=hashlib.sha256(file.read_bytes()).hexdigest()
   c=dict(scene_id='s',operator_id='E1',source_node=1,target_node=2,instruction='hold at entry',precondition='(and (held mug))',target_state='(and (held mug) (at-entry mug))')
   evidence=[dict(id='actual',path=str(file),sha256=digest)];calls=[]
   choice='revise_predecessor' if mode=='restore' else 'observe'
   experiments={'test':dict(choice=choice,description='bounded test',checkpoint={'state_id':'saved','manifest_sha256':'manifest'},predecessor_contract={**c,'operator_id':'E0','source_node':0,'target_node':1,'target_state':c['precondition']})}
   def diagnosis(context):
    target='changed' if mode=='target_change' else c['target_state']
    return dict(operator_id='E1',target_state=target,choice=choice,experiment_id='test',hypotheses=[dict(reason='Possible occlusion',evidence_ids=['actual'],uncertainty='Not proven')],evidence_ids=['actual'],reason='Inspect actual evidence',expected_observation='A visible held mug')
   def receipt(source=False):
    conditions=[{'literal':'(held mug)','verdict':'pass'}]
    if not source and mode!='missing':conditions.append({'literal':'(at-entry mug)','verdict':'pass'})
    endpoint=dict(action_id='source' if source else 'actual_action',observation_id='obs0' if source else 'obs1',image_sha256={str(file):digest})
    assessment=dict(scene_id='s',operator_id='E1',node_id=1 if source else 2,target_state=c['precondition'] if source else c['target_state'],**endpoint,source='vlm',complete_target_coverage=True,conditions=conditions,verdict='uncertain' if mode=='uncertain' and not source else 'pass')
    return dict(endpoint=endpoint,assessment=assessment)
   def dispatch(*args):
    calls.append('dispatch')
    if mode=='selfreport':return {'status':'completed'}
    result=receipt()
    if mode!='no_checkpoint':result['checkpoint']={'verified':True,'state_id':'saved-endpoint','observation_id':'obs1'}
    if mode!='no_source':result['source']=receipt(True)
    return result
   def verify(spec):calls.append('verify');return dict(spec,verified=True)
   def restore(spec):calls.append('restore');return dict(spec,verified=False)
   r=run_development(c,evidence=evidence,experiments=experiments,diagnose=diagnosis,dispatch=dispatch,output=root/'out',verify_checkpoint=verify,restore_checkpoint=restore)
   self.assertEqual(r['advance'],mode=='pass')
   if mode=='restore':self.assertEqual(calls,['verify','restore'])
   if mode=='target_change':self.assertFalse(calls)
   self.assertTrue((root/'out/development_receipt.json').is_file())
 def test_actual_pass(self):self.trial('pass')
 def test_target_cannot_change(self):self.trial('target_change')
 def test_model_selfreport_not_success(self):self.trial('selfreport')
 def test_uncertain_blocks(self):self.trial('uncertain')
 def test_full_literal_set_required(self):self.trial('missing')
 def test_actual_source_required(self):self.trial('no_source')
 def test_checkpoint_required(self):self.trial('no_checkpoint')
 def test_failed_restore_blocks_dispatch(self):self.trial('restore')

class SpecificationRevisionTests(unittest.TestCase):
 def run_revision(self, mode):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);evidence_file=root/'failure.json';evidence_file.write_text('{"held":true,"handle_occluded":true}')
   evidence=[dict(id='actual',path=str(evidence_file),sha256=hashlib.sha256(evidence_file.read_bytes()).hexdigest())]
   contract=dict(scene_id='s',operator_id='E1',source_node=1,target_node=2,instruction='approach',precondition='(and (held mug))',target_state='(and (held mug) (at-entry mug))')
   original=json.loads(json.dumps(contract));calls=[]
   experiment=dict(choice='revise_specification',description='Specify grasp region',graph_version='graph-v1')
   if mode=='no_version':experiment.pop('graph_version')
   def diagnose(context):
    return dict(operator_id='E1',target_state=contract['target_state'],choice='revise_specification',experiment_id='spec',hypotheses=[dict(reason='Grasp region may be underspecified',evidence_ids=['actual'],uncertainty='Occlusion alone does not prove infeasibility')],evidence_ids=['actual'],reason='Propose a stronger predecessor grasp specification',expected_observation='New graph explicitly constrains grasp region')
   def forbidden(*args):calls.append('physical');raise AssertionError('Physical path must not run')
   def revise(request):
    calls.append('revision')
    self.assertEqual(request['original_contract'],original)
    self.assertEqual(request['evidence'],evidence)
    self.assertFalse(request['constraints']['reuse_old_acceptance'])
    proposal=dict(revision_id='revision-1',base_graph_version='graph-v1',proposed_graph_version='graph-v2',changes=[dict(node_id=1,added_predicates=['(grasp-region mug body)'],reason='Keep handle accessible')])
    if mode=='stale':proposal['base_graph_version']='older'
    if mode=='same_version':proposal['proposed_graph_version']='graph-v1'
    if mode=='weakening':proposal['changes'][0]['removed_predicates']=['(held mug)']
    if mode=='receipt_reuse':proposal['accepted']=True
    if mode=='mutated_evidence':evidence_file.write_text('changed')
    if mode=='mutated_request':request['original_contract']['target_state']='weakened'
    return proposal
   result=run_development(contract,evidence=evidence,experiments={'spec':experiment},diagnose=diagnose,dispatch=forbidden,output=root/'out',verify_checkpoint=forbidden,restore_checkpoint=forbidden,revise_specification=None if mode=='no_callback' else revise)
   self.assertFalse(result['advance'])
   self.assertEqual(contract,original)
   self.assertNotIn('physical',calls)
   if mode in ('valid','mutated_request'):
    self.assertEqual(result['status'],'pending_new_graph_acceptance')
    self.assertEqual(result['revision_request']['original_contract'],original)
    self.assertFalse(result['old_acceptance_reusable'])
    self.assertTrue((root/'out/trial-00/revision_request.json').is_file())
    self.assertTrue((root/'out/trial-00/revision_proposal.json').is_file())
   else:self.assertEqual(result['status'],'blocked')
 def test_revision_is_pending_without_physical_dispatch(self):self.run_revision('valid')
 def test_mutating_callback_cannot_change_original(self):self.run_revision('mutated_request')
 def test_stale_graph_rejected(self):self.run_revision('stale')
 def test_same_graph_version_rejected(self):self.run_revision('same_version')
 def test_predicate_removal_rejected(self):self.run_revision('weakening')
 def test_old_receipt_acceptance_claim_rejected(self):self.run_revision('receipt_reuse')
 def test_missing_graph_version_rejected(self):self.run_revision('no_version')
 def test_missing_callback_rejected(self):self.run_revision('no_callback')
 def test_evidence_mutation_rejected(self):self.run_revision('mutated_evidence')

if __name__=='__main__':unittest.main()
