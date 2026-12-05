"""Verify grounded conjunctive PDDL paths with explicit negative evidence."""

import argparse
import json
from pathlib import Path

from .predicates import apply_effect, literals, parse_expression


def verify_record(record):
    result = record["decomposition"]
    issues = []
    symbols = {obj["pddl_name"].lower(): obj["simulator_id"] for obj in result["objects"]}
    arities = {}
    for item in result["predicates"]:
        declaration = parse_expression(item["declaration"])
        name = declaration[0]
        if any(token in name for token in ("visible", "occluded", "revealed", "observable")):
            raise ValueError(f"Visibility predicate is forbidden in construction graph: {name}")
        if name in arities:
            raise ValueError(f"Duplicate declaration: {name}")
        arities[name] = len(declaration) - 1

    def checked(expression):
        values = literals(expression, symbols)
        for _, predicate, arguments in values:
            if arities.get(predicate) != len(arguments):
                raise ValueError(f"Undeclared predicate or wrong arity: {predicate}")
        return values

    initial = checked(result["initial_state"])
    paths = []
    for path in result["paths"]:
        state = set(initial)
        origins = {literal: 0 for literal in state}
        connected = True
        path_issues = []
        outcome_reports = []
        for index, step in enumerate(path["atomic_steps"], 1):
            if step["index"] != index:
                path_issues.append({"step": index, "kind": "index", "message": "Non-contiguous step index"})
            precondition, effects = checked(step["precondition"]), checked(step["effect"])
            missing = precondition - state
            if missing:
                path_issues.append({"step": index, "kind": "missing_precondition", "literals": sorted(missing),
                                    "after_prior_failure": not connected})
            sources = set()
            for source in step["precondition_sources"]:
                values = checked(source["literal"])
                if len(values) != 1 or sources & values:
                    path_issues.append({"step": index, "kind": "source_shape", "source": source})
                sources.update(values)
                origin = source["source_step"]
                if type(origin) is not int or not 0 <= origin < index or any(origins.get(value) != origin for value in values):
                    path_issues.append({"step": index, "kind": "source_mismatch", "source": source})
            if sources != precondition:
                path_issues.append({"step": index, "kind": "source_coverage"})
            outcomes = step.get("additional_outcomes", [])
            if len(outcomes) > 1:
                raise ValueError("At most one additional outcome is allowed per subtask")
            success_state = apply_effect(state, effects)
            for outcome in outcomes:
                branch_issues = []
                branch_effects = checked(outcome["effect"])
                snapshot = checked(outcome["state_after"])
                branch_state = apply_effect(state, branch_effects)
                if missing or not connected:
                    branch_issues.append({"kind": "outcome_unreachable_source"})
                state_relation = ('source' if branch_state == state else
                                  'expected' if branch_state == success_state else 'distinct')
                # Existing outcomes can return to an existing state after vocabulary
                # normalization. Preserve their provenance without inventing a new
                # state. Newly proposed outcomes still have to add a distinct state.
                normalization = record.get("sequence_normalization", {})
                preserve_existing = (normalization.get("stage") == "before_predicate_unification"
                                     and normalization.get("preserve_existing_outcomes") is True)
                if state_relation != 'distinct' and not preserve_existing:
                    branch_issues.append({"kind": "outcome_duplicate_state"})
                if not snapshot or not snapshot <= branch_state:
                    branch_issues.append({"kind": "outcome_unsupported_state_after"})
                for sign, predicate, arguments in branch_effects:
                    if not sign and (True, predicate, arguments) not in state:
                        branch_issues.append({"kind": "outcome_unestablished_deletion", "predicate": predicate})
                for issue in branch_issues:
                    issue.update({"step": index, "outcome_id": outcome["outcome_id"]})
                outcome_reports.append({"step": index, "outcome_id": outcome["outcome_id"],
                                        "state_relation": state_relation,
                                        "valid": not branch_issues, "issues": branch_issues})
                path_issues.extend(branch_issues)
            if missing or not connected:
                connected = False
                continue
            for sign, predicate, arguments in effects:
                opposite = (not sign, predicate, arguments)
                state.discard(opposite)
                origins.pop(opposite, None)
                value = (sign, predicate, arguments)
                state.add(value)
                origins[value] = index
            if "state_after" in step:
                snapshot = checked(step["state_after"])
                if not snapshot <= state:
                    path_issues.append({"step": index, "kind": "unsupported_state_after",
                                        "literals": sorted(snapshot - state)})
        paths.append({"path_id": path["path_id"], "connected": connected,
                      "provenance_valid": not any(issue["kind"].startswith("source") for issue in path_issues),
                      "additional_outcomes": outcome_reports,
                      "valid": connected and not path_issues, "issues": path_issues})
        issues.extend(path_issues)
    return {"scene_id": record["scene_id"], "task": record["task"]["name"],
            "status": "verified" if paths else "no_path", "valid": bool(paths) and not issues,
            "paths": paths}


def verify_records(records):
    reports = []
    for record in records:
        if record.get("status") != "generated":
            continue
        try:
            reports.append(verify_record(record))
        except (ValueError, KeyError, TypeError, IndexError) as error:
            reports.append({"scene_id": record["scene_id"], "task": record["task"]["name"],
                            "status": "parse_error", "valid": False, "error": str(error), "paths": []})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = verify_records(json.loads(args.input.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    print(f"{len(reports)} tasks; {sum(report['valid'] for report in reports)} fully valid")


if __name__ == "__main__":
    main()
