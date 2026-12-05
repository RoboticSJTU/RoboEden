"""Bounded, evidence-bound diagnosis and experiments for one development operator.

The injected model chooses among explicitly available experiments. Callbacks own
actual observation, skill development, execution and checkpoint operations. Model
judgments never authorize successor advancement; only bound actual VLM receipts do.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from .operator_contract import validate_contract, acceptance_gate

CHOICES = {'observe', 'repair_current', 'revise_predecessor', 'diagnose', 'revise_specification'}


def evidence_index(evidence):
    result = {}
    for item in evidence:
        if not isinstance(item, dict) or not item.get('id') or item['id'] in result:
            raise ValueError('Evidence identifiers must be unique and nonempty')
        path = Path(item['path'])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Evidence hash mismatch: ' + item['id'])
        result[item['id']] = deepcopy(item)
    if not result:
        raise ValueError('Actual evidence is required')
    return result


def validate_decision(decision, contract, evidence, experiments):
    allowed = {'operator_id', 'target_state', 'choice', 'experiment_id', 'hypotheses', 'evidence_ids', 'reason', 'expected_observation'}
    if not isinstance(decision, dict) or set(decision) != allowed:
        raise ValueError('Decision schema mismatch')
    if decision['operator_id'] != contract['operator_id'] or decision['target_state'] != contract['target_state']:
        raise ValueError('Diagnosis changed the current operator or target')
    choice = decision['choice']
    if choice not in CHOICES:
        raise ValueError('Unknown decision choice')
    refs = decision['evidence_ids']
    if not isinstance(refs, list) or not refs or any(x not in evidence for x in refs):
        raise ValueError('Decision must cite verified evidence')
    hypotheses = decision['hypotheses']
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError('Reason hypotheses are required')
    for hypothesis in hypotheses:
        if not isinstance(hypothesis, dict) or set(hypothesis) != {'reason','evidence_ids','uncertainty'}:
            raise ValueError('Hypothesis schema mismatch')
        if not hypothesis['reason'] or not hypothesis['uncertainty'] or not hypothesis['evidence_ids'] or any(x not in evidence for x in hypothesis['evidence_ids']):
            raise ValueError('Hypothesis needs evidence and uncertainty')
    if not decision['reason'] or not decision['expected_observation']:
        raise ValueError('Decision reasoning and expected observation required')
    experiment = experiments.get(decision['experiment_id'])
    if experiment is None or experiment.get('choice') != choice:
        raise ValueError('Experiment is not authorized for this choice')
    if choice == 'revise_predecessor' and not experiment.get('checkpoint'):
        raise ValueError('Predecessor revision requires an explicit checkpoint')
    if choice == 'revise_predecessor' and any(not experiment['checkpoint'].get(k) for k in ('state_id','manifest_sha256')):
        raise ValueError('Checkpoint identity and manifest hash required')
    if choice == 'revise_specification' and not isinstance(experiment.get('graph_version'), str):
        raise ValueError('Specification revision requires original graph_version')
    if choice == 'revise_specification' and not experiment['graph_version'].strip():
        raise ValueError('Specification revision requires nonempty graph_version')
    return deepcopy(decision)


def actual_gate(contract, trial):
    """Absence of actual node evidence means pending, never model success."""
    if not trial.get('endpoint') or not trial.get('assessment'):
        return {'advance':False,'status':'pending_actual_acceptance'}
    endpoint, assessment = trial['endpoint'], trial['assessment']
    if not isinstance(endpoint.get('image_sha256'),dict) or not endpoint['image_sha256']:
        raise ValueError('Actual image hash mapping required')
    for path, digest in endpoint['image_sha256'].items():
        if not Path(path).is_file() or hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Endpoint image bytes changed')
    # Enforce all literals, including negatives, not a claimed coverage boolean.
    from collections import Counter
    text = contract['target_state'].strip()
    if not text.startswith('(and') or not text.endswith(')'):
        raise ValueError('Full conjunction target required')
    inner = text[4:-1];depth=0;start=None;literals=[]
    for i,char in enumerate(inner):
        if char=='(':
            if depth==0:start=i
            depth+=1
        elif char==')':
            depth-=1
            if depth==0:literals.append(' '.join(inner[start:i+1].split()))
            if depth<0:raise ValueError('Malformed target')
    if depth or not literals:
        raise ValueError('Malformed target')
    checks=assessment.get('conditions',[])
    if len(set(literals))!=len(literals) or Counter(' '.join(x.get('literal','').split()) for x in checks)!=Counter(literals):
        raise ValueError('Actual assessment does not cover full target literals')
    return acceptance_gate(contract,endpoint,assessment)


def specification_request(contract, decision, evidence, experiment):
    """Create immutable provenance for task decomposition, never a new contract."""
    original = deepcopy(contract)
    serialized = json.dumps(original, sort_keys=True, separators=(',', ':')).encode()
    return dict(
        schema_version=1, original_graph_version=experiment['graph_version'],
        original_contract=original,
        original_contract_sha256=hashlib.sha256(serialized).hexdigest(),
        diagnosis=deepcopy(decision), evidence=deepcopy(list(evidence.values())),
        constraints=dict(preserve_originals=True, allow_target_weakening=False,
                         reuse_old_acceptance=False, require_graph_rebuild=True,
                         require_new_graph_acceptance=True),
    )


def validate_specification_proposal(proposal, request):
    """Accept an additive specification proposal, never its execution/acceptance.

    Graph rebuilding owns predicate parsing, consistency checks and propagation.
    These records are proposed additions only; removal/replacement of old facts
    or a claim that an old receipt accepts a new version is not supported.
    """
    fields = {'revision_id', 'base_graph_version', 'proposed_graph_version', 'changes'}
    if not isinstance(proposal, dict) or set(proposal) != fields:
        raise ValueError('Specification proposal schema mismatch')
    for key in ('revision_id', 'base_graph_version', 'proposed_graph_version'):
        if not isinstance(proposal[key], str) or not proposal[key].strip():
            raise ValueError('Specification version identity must be nonempty')
    if proposal['base_graph_version'] != request['original_graph_version']:
        raise ValueError('Specification proposal has stale graph version')
    if proposal['proposed_graph_version'] == proposal['base_graph_version']:
        raise ValueError('Specification proposal must use a new graph version')
    if not isinstance(proposal['changes'], list) or not proposal['changes']:
        raise ValueError('Specification proposal needs explicit additions')
    for change in proposal['changes']:
        if not isinstance(change, dict) or set(change) != {'node_id', 'added_predicates', 'reason'}:
            raise ValueError('Only additive predicate proposals are supported')
        if not isinstance(change['node_id'], (int, str)) or isinstance(change['node_id'], bool) or not str(change['node_id']).strip():
            raise ValueError('Specification change requires original node identity')
        facts = change['added_predicates']
        if not isinstance(facts, list) or not facts or any(not isinstance(fact, str) or not fact.strip() for fact in facts):
            raise ValueError('Specification additions must be nonempty predicates')
        if not isinstance(change['reason'], str) or not change['reason'].strip():
            raise ValueError('Specification change requires a reason')
    return deepcopy(proposal)


def run_development(contract, *, evidence, experiments, diagnose, dispatch,
                    output, max_trials=2, baseline=None,
                    verify_checkpoint=None, restore_checkpoint=None,
                    revise_specification=None):
    """Run bounded diagnose->experiment->actual compare cycles.

    revise_specification(request) is a dedicated non-physical callback. It returns
    {revision_id, base_graph_version, proposed_graph_version, changes}, where each
    change contains {node_id, added_predicates, reason}. Only a pending proposal is
    saved; the caller must rebuild graphs/plans and obtain new-version acceptance.
    No dispatch, restore, target mutation or old-receipt reuse occurs on this branch.

    diagnose receives current contract, verified evidence references, allowlisted
    experiment descriptions and previous trials. It returns validate_decision's
    exact schema. dispatch receives (decision, unchanged_contract, experiment),
    and returns optional endpoint/assessment plus new evidence references.
    Checkpoint callbacks receive the allowlisted experiment's checkpoint spec;
    both must return verified=True with identical state_id and manifest_sha256.
    dispatch MUST verify actual source before any effects (including after a restored/revised predecessor), then return source={endpoint,assessment}, target endpoint/assessment and checkpoint={verified,state_id,observation_id}. The coordinator revalidates receipts after dispatch; this is not a tool firewall. A passing target without its verified saved checkpoint cannot advance.
    """
    c=validate_contract(contract)
    if not isinstance(max_trials,int) or not 1<=max_trials<=10:
        raise ValueError('max_trials must be between 1 and 10')
    folder=Path(output);folder.mkdir(parents=True,exist_ok=False)
    report={'contract':c,'status':'blocked','advance':False,'trials':[]}
    current=evidence_index(evidence)
    baseline_gate=actual_gate(c,baseline) if baseline else {'advance':False,'status':'no_baseline_acceptance'}
    report['baseline_gate']=baseline_gate
    try:
        for number in range(max_trials):
            current=evidence_index(list(current.values()))
            context={'contract':deepcopy(c),'evidence':list(current.values()),'experiments':deepcopy(experiments),'trials':deepcopy(report['trials'])}
            decision=validate_decision(diagnose(context),c,current,experiments)
            step={'index':number,'decision':decision}
            report['trials'].append(step)
            trial_dir=folder/f'trial-{number:02d}';trial_dir.mkdir()
            (trial_dir/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
            experiment=deepcopy(experiments[decision['experiment_id']])
            if decision['choice']=='revise_specification':
                if revise_specification is None:
                    raise ValueError('Specification revision callback unavailable')
                evidence_index(list(current.values()))
                request=specification_request(c,decision,current,experiment)
                (trial_dir/'revision_request.json').write_text(json.dumps(request,indent=2)+'\n')
                proposal=validate_specification_proposal(
                    revise_specification(deepcopy(request)),request)
                evidence_index(list(current.values()))
                (trial_dir/'revision_proposal.json').write_text(json.dumps(proposal,indent=2)+'\n')
                step.update(revision_request=request,revision_proposal=proposal,
                            status='pending_new_graph_acceptance',advance=False)
                report.update(status='pending_new_graph_acceptance',advance=False,
                              revision_request=request,revision_proposal=proposal,
                              old_acceptance_reusable=False)
                break
            if decision['choice']=='revise_predecessor':
                if verify_checkpoint is None or restore_checkpoint is None:
                    raise ValueError('Verified checkpoint adapters unavailable')
                spec=experiment['checkpoint']
                predecessor=validate_contract(experiment.get('predecessor_contract'))
                if predecessor['scene_id']!=c['scene_id'] or predecessor['target_node']!=c['source_node'] or predecessor['target_state']!=c['precondition']:
                    raise ValueError('Predecessor contract does not connect to current source')
                checked=verify_checkpoint(deepcopy(spec))
                if checked.get('verified') is not True or any(checked.get(k)!=spec.get(k) for k in ('state_id','manifest_sha256')):
                    raise ValueError('Predecessor checkpoint identity mismatch')
                restored=restore_checkpoint(deepcopy(spec))
                if restored.get('verified') is not True or any(restored.get(k)!=spec.get(k) for k in ('state_id','manifest_sha256')):
                    raise ValueError('Restored predecessor identity mismatch')
                step['restore']=restored
            # Revalidate source evidence after model latency and before dispatch.
            evidence_index(list(current.values()))
            result=dispatch(deepcopy(decision),deepcopy(c),experiment)
            if not isinstance(result,dict):raise ValueError('Trial receipt must be an object')
            if result.get('endpoint') or result.get('assessment'):
                source_contract={**c,'target_node':c['source_node'],'target_state':c['precondition']}
                source_gate=actual_gate(source_contract,result.get('source',{}))
                if not source_gate.get('advance'):
                    raise ValueError('Actual source acceptance required before target comparison')
                step['source_gate']=source_gate
            gate=actual_gate(c,result)
            step.update(result=result,gate=gate,comparison={'baseline_accepted':baseline_gate['advance'],'new_accepted':gate['advance'],'new_observation_id':result.get('endpoint',{}).get('observation_id')})
            (folder/f'trial-{number:02d}.json').write_text(json.dumps(step,indent=2)+'\n')
            if gate['advance']:
                checkpoint=result.get('checkpoint',{})
                if checkpoint.get('verified') is not True or not checkpoint.get('state_id') or checkpoint.get('observation_id')!=result['endpoint']['observation_id']:
                    report.update(status='target_accepted_checkpoint_pending',target_accepted=True,advance=False)
                    break
                report.update(status='accepted',target_accepted=True,advance=True)
                break
            additions=evidence_index(result['evidence']) if result.get('evidence') else {}
            for key,value in additions.items():
                if key in current and current[key]!=value:raise ValueError('Evidence identifier rebound')
                current[key]=value
            if not additions:
                report['stop_reason']='No new actual evidence for another diagnosis'
                break
        return report
    except Exception as exc:
        report.update(status='blocked',advance=False,error=str(exc))
        return report
    finally:
        (folder/'development_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
