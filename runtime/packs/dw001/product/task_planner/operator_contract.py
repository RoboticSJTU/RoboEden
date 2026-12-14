"""Single-operator development input and receipt-bound acceptance gate."""
import json

REQUIRED = ('scene_id', 'operator_id', 'source_node', 'target_node', 'instruction', 'precondition', 'target_state')

def validate_contract(contract):
    if not isinstance(contract, dict):
        raise ValueError('Operator contract must be an object')
    for key in REQUIRED:
        if key not in contract or contract[key] is None or str(contract[key]).strip() == '':
            raise ValueError('Missing operator field: ' + key)
    return {key: contract[key] for key in REQUIRED}

def operator_instruction(contract):
    return 'Current development operator only:\n' + json.dumps(validate_contract(contract), ensure_ascii=False, indent=2)

OPERATOR_PROMPT = '''Execute only the supplied current development operator using the current camera images, available skill descriptions and applicability conditions, and generic experience.
The development coordinator owns the task path and next operator. Do not choose a different task, advance to a successor operator, or optimize the overall task at the expense of this operator's target state.
Select skills and observation or recovery actions within this operator's scope. If its precondition is not established, stop and report the mismatch. Do not prepare an unrelated predecessor or silently change the target.
An assistance skill may only be used if its entire declared effect stays within this operator's authorized scope and reaches this exact target. If assistance would skip the target (for example replacing a held-object node with a released-object state), stop and request coordinator replanning; do not call it and claim success.
Your completed result is a candidate only. The coordinator must bind the actual endpoint observation to an independent full-target VLM assessment before advancing. Do not call a successor even if the target appears satisfied.
'''

def acceptance_gate(contract, endpoint, assessment):
    """Return a gate receipt; planner self-reports cannot advance the path."""
    c = validate_contract(contract)
    required = {'scene_id': c['scene_id'], 'operator_id': c['operator_id'],
                'node_id': c['target_node'], 'target_state': c['target_state']}
    for key, expected in required.items():
        if assessment.get(key) != expected:
            raise ValueError('Assessment contract mismatch: ' + key)
    for key in ('action_id', 'observation_id'):
        if not endpoint.get(key) or assessment.get(key) != endpoint[key]:
            raise ValueError('Assessment endpoint mismatch: ' + key)
    if assessment.get('source') != 'vlm' or not assessment.get('image_sha256'):
        raise ValueError('Actual-image VLM evidence is required')
    if assessment['image_sha256'] != endpoint.get('image_sha256'):
        raise ValueError('Assessment image mismatch')
    checks = assessment.get('conditions', [])
    passed = (assessment.get('complete_target_coverage') is True and checks
              and all(x.get('verdict') == 'pass' for x in checks)
              and assessment.get('verdict') == 'pass')
    return dict(scene_id=c['scene_id'], operator_id=c['operator_id'],
                node_id=c['target_node'], action_id=endpoint['action_id'],
                observation_id=endpoint['observation_id'], advance=bool(passed),
                status='accepted' if passed else 'blocked')


def operator_candidate_result(result):
    """Normalize an execution conclusion without granting node acceptance."""
    result = dict(result)
    result.setdefault("planner_status", result["status"])
    result["status"] = (
        "awaiting_vlm_acceptance"
        if result["status"] in ("completed", "awaiting_vlm_acceptance")
        else "stopped"
    )
    result["advance_authorized"] = False
    result["execution_mode"] = "single_operator_development"
    return result
