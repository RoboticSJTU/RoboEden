"""Host-side development path ledger; never a product action selector.

An operator callback executes exactly one declared operator. A fresh observation
callback then obtains robot RGB; visual acceptance gates the next transition.
State IDs denote development lineage only and are never simulator predicates.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def _now():
    return datetime.now(timezone.utc).isoformat()


class PathRunner:
    def __init__(self, directory, *, path_id, initial_state, source_version):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.directory / "registry.json"
        self.events_path = self.directory / "events.jsonl"
        if self.registry_path.exists():
            self.registry = json.loads(self.registry_path.read_text())
            if self.registry["path_id"] != path_id or self.registry["source_version"] != source_version:
                raise ValueError("Path/source version mismatch")
        else:
            self.registry = {"path_id": path_id, "source_version": source_version,
                             "current_state": initial_state, "blocked": False, "attempts": []}
            self._save()

    def _save(self):
        temporary = self.registry_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.registry, indent=2) + "\n")
        temporary.replace(self.registry_path)

    def _event(self, event):
        with self.events_path.open("a") as stream:
            stream.write(json.dumps(event) + "\n")

    def restore_parent(self, parent_state, *, restoration_receipt):
        """Record an externally validated restore; this method does not restore physics."""
        if not restoration_receipt:
            raise ValueError("Actual validated restoration receipt required")
        self._event({"event": "parent_restored", "time": _now(), "parent_state": parent_state,
                     "restoration_receipt": str(restoration_receipt)})
        self.registry.update(current_state=parent_state, blocked=False)
        self._save()

    def record_completed_operator(self, *, operator_id, operator_version, reuse_trial,
                                  target_state, receipt, execution_started_at,
                                  execution_ended_at, acceptance, expected_condition_ids,
                                  process_boundary=False):
        """Ingest an already executed external operator; never replay it.

        Source timestamps come from the original receipt. The ingestion timestamp
        is separate; no synthetic execution-start event is emitted.
        """
        if self.registry["blocked"]:
            raise RuntimeError("Path blocked")
        if not isinstance(receipt, str) or not receipt or len(receipt) > 1024:
            raise ValueError("Bounded receipt string required")
        attempt = {"attempt_id": uuid4().hex, "operator_id": operator_id,
                   "operator_version": operator_version, "reuse_trial": reuse_trial,
                   "parent_state": self.registry["current_state"], "target_state": target_state,
                   "ingested_at": _now(), "execution_kind": "physical", "execution_receipt": receipt,
                   "start": execution_started_at, "end": execution_ended_at,
                   "recorded_at": _now(), "return_policy": "explicit_boundaries",
                   "process_boundary": process_boundary, "verdict": "uncertain"}
        self.registry["blocked"] = True
        try:
            from .vlm_acceptance import _parse
            record = acceptance["result"]
            parsed = _parse({"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps(record)}]}]}, expected_condition_ids)
            observation_id = acceptance["request"]["observation_id"]
            if not observation_id or observation_id == self.registry.get("last_observation_id"):
                raise ValueError("New observation required")
            attempt.update(acceptance=acceptance, verdict=parsed["verdict"])
            if parsed["verdict"] == "pass":
                self.registry.update(current_state=target_state, blocked=False, last_observation_id=observation_id)
        except Exception as exc:
            attempt["error_type"] = type(exc).__name__
        self.registry["physical_observation_id"] = acceptance.get("request", {}).get("observation_id")
        self.registry["attempts"].append(attempt)
        self._event(dict(attempt, event="completed_operator_ingested"))
        self._save()
        return attempt

    def recover_with_observation(self, *, parent_attempt_id, observation_action_receipt,
                                 target_state, acceptance, expected_condition_ids,
                                 recovery_kind="active_perception"):
        """Assess actual state after physical recovery, without restore or replay.

        current_state denotes the last accepted logical node, not physical state.
        The parent and AP receipts preserve the separate physical lineage.
        """
        if recovery_kind not in {"active_perception", "corrective_manipulation"}:
            raise ValueError("Explicit recovery kind required")
        if not self.registry["blocked"]:
            raise ValueError("Recovery requires a blocked attempt")
        parents = [a for a in self.registry["attempts"] if a["attempt_id"] == parent_attempt_id]
        if not parents or parents[-1]["verdict"] == "pass":
            raise ValueError("Unaccepted parent attempt required")
        if not isinstance(observation_action_receipt, str) or not observation_action_receipt or len(observation_action_receipt) > 1024:
            raise ValueError("Explicit physical observation receipt required")
        event = {"attempt_id": uuid4().hex, "event": "physical_recovery", "recovery_kind": recovery_kind,
                 "parent_attempt_id": parent_attempt_id,
                 "parent_action_receipt": parents[-1].get("execution_receipt"),
                 "observation_action_receipt": observation_action_receipt,
                 "target_state": target_state, "recorded_at": _now(), "verdict": "uncertain"}
        try:
            from .vlm_acceptance import _parse
            result = acceptance["result"]
            parsed = _parse({"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps(result)}]}]}, expected_condition_ids)
            observation_id = acceptance["request"]["observation_id"]
            parent_observation = parents[-1].get("acceptance", {}).get("request", {}).get("observation_id")
            if not observation_id or observation_id == parent_observation:
                raise ValueError("Physical recovery requires a new observation")
            event.update(acceptance=acceptance, verdict=parsed["verdict"])
            self.registry["physical_observation_id"] = observation_id
            if parsed["verdict"] == "pass":
                self.registry.update(current_state=target_state, blocked=False, last_observation_id=observation_id)
        except Exception as exc:
            event["error_type"] = type(exc).__name__
        self.registry.setdefault("recoveries", []).append(event)
        self._event(event)
        self._save()
        return event

    def run_operator(self, *, operator_id, operator_version, reuse_trial, target_state,
                     execute, accept_current_rgb, execution_kind="physical", assistance_scope=None,
                     process_boundary=False, return_policy="explicit_boundaries", expected_condition_ids=None):
        """Callbacks return bounded receipts; acceptance returns AcceptanceClient record.

        No action outputs are forwarded to the VLM. The acceptance callback must
        acquire a fresh configured-robot RGB observation after execution returns.
        A non-pass blocks graph continuation until restoration or physical observation recovery.
        """
        if return_policy != "explicit_boundaries" or not isinstance(process_boundary, bool):
            raise ValueError("Explicit boundary policy and boolean process_boundary required")
        if self.registry["blocked"]:
            raise RuntimeError("Path blocked; restore the actual parent before retry")
        if execution_kind not in {"physical", "assistance", "active_perception"}:
            raise ValueError("Unknown execution kind")
        if execution_kind == "assistance" and not assistance_scope:
            raise ValueError("Assistance scope required")
        attempt = {"attempt_id": uuid4().hex, "operator_id": operator_id,
                   "operator_version": operator_version, "reuse_trial": reuse_trial,
                   "parent_state": self.registry["current_state"], "target_state": target_state,
                   "execution_kind": execution_kind, "assistance_scope": assistance_scope,
                   "process_boundary": process_boundary, "return_policy": return_policy,
                   "start": _now(), "verdict": "uncertain"}
        # Persist in-flight blocking before invoking anything that may change physics.
        self.registry["blocked"] = True
        self.registry["attempts"].append(attempt)
        self._save()
        self._event(dict(attempt, event="operator_started"))
        try:
            receipt = execute()
            # Store only an explicit receipt reference, never arbitrary tool payloads.
            if not isinstance(receipt, str) or not receipt or len(receipt) > 1024:
                raise ValueError("Execution must return an explicit bounded receipt path or ID string")
            attempt["execution_receipt"] = receipt
            evidence = accept_current_rgb()
            observation_id = evidence.get("request", {}).get("observation_id")
            if not isinstance(observation_id, str) or not observation_id or observation_id == self.registry.get("last_observation_id"):
                raise ValueError("A new current robot observation ID is required per node")
            verdict = evidence["result"]["verdict"]
            conditions = evidence["result"].get("conditions", [])
            if expected_condition_ids is not None:
                ids = [condition.get("id") for condition in conditions]
                if len(ids) != len(expected_condition_ids) or set(ids) != set(expected_condition_ids):
                    raise ValueError("Node condition set mismatch")
            if verdict not in {"pass", "fail", "uncertain"}:
                raise ValueError("Invalid acceptance verdict")
            if verdict == "pass" and (not conditions or any(c.get("verdict") != "pass" for c in conditions)):
                raise ValueError("Invalid pass evidence")
            attempt["verdict"] = verdict
            attempt["acceptance"] = evidence
            if verdict == "pass":
                self.registry.update(current_state=target_state, blocked=False, last_observation_id=observation_id)
        except Exception as exc:
            attempt["error_type"] = type(exc).__name__
        attempt["end"] = _now()
        self._event(dict(attempt, event="operator_finished"))
        self._save()
        return attempt

    def assess_reuse(self, *, operator_id, operator_version, reuse_trial, target_state,
                     source_attempt_id, accept_same_rgb, expected_condition_ids):
        """Judge a scope reuse at an accepted endpoint, with no physical execution.

        Same observation is intentional. Trusted callback must use the source RGB.
        Failure does not invalidate the source node; target is never advanced.
        """
        if self.registry['blocked']:
            raise RuntimeError('Cannot reuse an unaccepted physical endpoint')
        sources = [a for a in self.registry['attempts'] + self.registry.get('recoveries', []) if a['attempt_id'] == source_attempt_id]
        if len(sources) != 1:
            raise ValueError('Unique source attempt required')
        source = sources[0]
        if source['verdict'] != 'pass' or source['target_state'] != self.registry['current_state']:
            raise ValueError('Source must be the current accepted endpoint')
        source_observation = source['acceptance']['request']['observation_id']
        attempt = {'attempt_id': uuid4().hex, 'operator_id': operator_id,
                   'operator_version': operator_version, 'reuse_trial': reuse_trial,
                   'parent_state': self.registry['current_state'], 'target_state': target_state,
                   'execution_kind': 'scope_reuse_no_execution',
                   'source_attempt_id': source_attempt_id,
                   'source_receipt': source.get('execution_receipt', source.get('observation_action_receipt', source.get('source_receipt'))),
                   'start': _now(), 'verdict': 'uncertain'}
        try:
            evidence = accept_same_rgb()
            if evidence.get('request', {}).get('observation_id') != source_observation:
                raise ValueError('Scope reuse must identify the same source observation')
            conditions = evidence['result']['conditions']
            ids = [c['id'] for c in conditions]
            if not expected_condition_ids or len(ids) != len(expected_condition_ids) or set(ids) != set(expected_condition_ids):
                raise ValueError('Reuse condition set mismatch')
            states = [c['verdict'] for c in conditions]
            if any(state not in {'pass', 'fail', 'uncertain'} for state in states):
                raise ValueError('Invalid reuse condition verdict')
            aggregate = 'fail' if 'fail' in states else 'uncertain' if 'uncertain' in states else 'pass'
            if evidence['result']['verdict'] != aggregate:
                raise ValueError('Reuse aggregate mismatch')
            attempt['acceptance'] = evidence
            attempt['verdict'] = aggregate
            if aggregate == 'pass':
                self.registry['current_state'] = target_state
        except Exception as exc:
            attempt['error_type'] = type(exc).__name__
        attempt['end'] = _now()
        self.registry['attempts'].append(attempt)
        self._event(dict(attempt, event='reuse_assessed'))
        self._save()
        return attempt
