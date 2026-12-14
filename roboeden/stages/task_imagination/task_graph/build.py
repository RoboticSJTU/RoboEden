"""Build raw and region graphs from verified state transitions."""

from collections import defaultdict
from copy import deepcopy
import re

from roboeden.stages.task_imagination.proposal.task_text import instruction
from .predicates import apply_effect, literals
from .inclusion import build_subset_relations


def pddl_state(state, names):
    terms = []
    for positive, predicate, arguments in sorted(state):
        atom = "(" + " ".join([predicate, *[names[argument] for argument in arguments]]) + ")"
        terms.append(atom if positive else f"(not {atom})")
    return "(and\n" + "\n".join("  " + term for term in terms) + "\n)" if terms else "(and)"


def build_scene_graph(records, verification):
    nodes, edges, tasks = [], [], []
    state_ids = {}
    names = {}
    for record in records:
        for item in record["decomposition"]["objects"]:
            identifier = item["simulator_id"]
            if identifier not in names:
                name = re.sub(r"[^a-z0-9-]", "-", identifier.lower())
                if not name or not name[0].isalpha():
                    name = "obj-" + name
                base, number = name, 2
                while name in names.values():
                    name = f"{base}-{number}"
                    number += 1
                names[identifier] = name

    def get_node(state, task_id, path_id, position, lane, initial=False, terminal=False, display_state=None, outcome_id=None):
        display_state = state if display_state is None else display_state
        key = (tuple(sorted(state)), tuple(sorted(display_state)))
        if key not in state_ids:
            row, column = divmod(position, 5)
            if row % 2:
                column = 4 - column
            state_ids[key] = len(nodes)
            nodes.append({"id": len(nodes), "label": f"S{len(nodes)}", "state": pddl_state(display_state, names),
                          "verification_state": pddl_state(state, names), "verification_facts": len(state),
                          "facts": len(display_state), "task_ids": [], "occurrences": [], "initial": False,
                          "terminal": False, "additional_outcome": False,
                          "x": 110 + column * 220, "y": 100 + (lane + row) * 170})
        node = nodes[state_ids[key]]
        if task_id not in node["task_ids"]:
            node["task_ids"].append(task_id)
        node["occurrences"].append({"task_id": task_id, "path_id": path_id,
                                    "position": position if outcome_id is None else f"{position}:{outcome_id}",
                                    "outcome_id": outcome_id or "expected"})
        node["initial"] |= initial
        node["terminal"] |= terminal
        node["additional_outcome"] |= outcome_id is not None
        return node["id"]

    lane = 0
    for task_id, record in enumerate(records):
        result = record["decomposition"]
        check = verification[record["task"]["name"]]
        task = {"id": task_id, "name": record["task"]["name"], "instruction": instruction(record["task"]),
                "instruction_zh": instruction(record.get("task_zh") or {}, language="zh"),
                "assessment": result.get("assessment", ""), "feasible": result.get("feasible"),
                "verification": check, "paths": result["paths"], "predicates": result["predicates"],
                "objects": result["objects"], "initial_state": result["initial_state"],
                "unsupported_parts": result.get("unsupported_parts", [])}
        if "required_initial_facts" in result:
            task["required_initial_facts"] = result["required_initial_facts"]
        tasks.append(task)
        symbols = {obj["pddl_name"].lower(): obj["simulator_id"] for obj in result["objects"]}
        for path in result["paths"]:
            state = set(literals(result["initial_state"], symbols))
            current = get_node(state, task_id, path["path_id"], 0, lane, initial=True,
                               terminal=result.get("feasible") is True and path.get("complete", "required_initial_facts" in result) is True
                               and not path["atomic_steps"])
            path_check = next(item for item in check["paths"] if item["path_id"] == path["path_id"])
            for position, step in enumerate(path["atomic_steps"], 1):
                precondition = literals(step["precondition"], symbols)
                if not precondition <= state:
                    task["graph_error"] = f"Unmet conditions at step {position} of {path['path_id']}; no later states were drawn."
                    break
                effects = literals(step["effect"], symbols)
                source_state = frozenset(state)
                for positive, predicate, arguments in effects:
                    state.discard((not positive, predicate, arguments))
                    state.add((positive, predicate, arguments))
                snapshot = literals(step["state_after"], symbols) if "state_after" in step else state
                if not snapshot <= state:
                    task["graph_error"] = f"Unestablished facts in state_after at step {position}; displaying the full verified state instead."
                    snapshot = state
                target = get_node(state, task_id, path["path_id"], position, lane,
                                  terminal=position == len(path["atomic_steps"]), display_state=snapshot)
                edges.append({"id": len(edges), "source": current, "target": target, "task_id": task_id,
                              "path_id": path["path_id"], "step": step,
                              "outcome_id": "expected",
                              "precondition": pddl_state(precondition, names), "effect": pddl_state(effects, names),
                              "issues": [issue for issue in path_check["issues"]
                                         if issue["step"] == step["index"] and "outcome_id" not in issue]})
                for outcome in step.get("additional_outcomes", []):
                    report = next(item for item in path_check["additional_outcomes"]
                                  if item["step"] == step["index"] and item["outcome_id"] == outcome["outcome_id"])
                    if not report["valid"]:
                        task.setdefault("outcome_graph_errors", []).append(report)
                        continue
                    branch_effects = literals(outcome["effect"], symbols)
                    branch_state = apply_effect(source_state, branch_effects)
                    branch_snapshot = literals(outcome["state_after"], symbols)
                    branch_target = get_node(branch_state, task_id, path["path_id"], position,
                                             lane + (len(path["atomic_steps"]) + 5) // 5,
                                             display_state=branch_snapshot, outcome_id=outcome["outcome_id"])
                    branch_step = {**step, "effect": outcome["effect"], "state_after": outcome["state_after"],
                                   "completion": outcome["description"]}
                    branch_step.pop("additional_outcomes", None)
                    edges.append({"id": len(edges), "source": current, "target": branch_target,
                                  "task_id": task_id, "path_id": path["path_id"], "step": branch_step,
                                  "outcome_id": outcome["outcome_id"], "outcome_description": outcome["description"],
                                  "outcome_evidence": outcome["evidence"],
                                  "precondition": pddl_state(precondition, names), "effect": pddl_state(branch_effects, names),
                                  "issues": report["issues"] + [issue for issue in path_check["issues"]
                                             if issue["step"] == step["index"] and "outcome_id" not in issue]})
                current = target
            rows = (len(path["atomic_steps"]) + 5) // 5
            lane += rows * (2 if any(step.get("additional_outcomes") for step in path["atomic_steps"]) else 1) + 1
    return {"scene_id": records[0]["scene_id"], "nodes": nodes, "edges": edges, "tasks": tasks,
            "object_symbols": names, "lane_count": lane}


def build_region_graph(graph):
    """Build fixed regions, deduplicate equal formulas, and record inclusion.

    Proper subsets remain distinct nodes; only exact region equality changes
    operator endpoints. Equal grounded operators share a group while edges
    retain every original task/path/step occurrence for trajectory playback.
    """
    symbols = {name: identifier for identifier, name in graph["object_symbols"].items()}
    components = defaultdict(list)
    bases = {}
    for node in graph["nodes"]:
        display = literals(node["state"], symbols)
        full_state = literals(node["verification_state"], symbols)
        scope = {argument for term in display for argument in term[2]}
        formula = frozenset(
            term for term in full_state
            if not scope or not term[2] or
            (term[0] and set(term[2]) & scope) or
            (not term[0] and set(term[2]) <= scope))
        bases[node["id"]] = {"kind": "display_object_projection", "scope": sorted(scope)}
        components[formula].append(node)

    nodes, node_mapping, regions = [], {}, {}
    for formula, variants in sorted(components.items(), key=lambda item: min(node["id"] for node in item[1])):
        variants = sorted(variants, key=lambda node: node["id"])
        node = deepcopy(variants[0])
        node["id"] = len(nodes)
        node["label"] = f"R{node['id']}"
        node["region_formula"] = pddl_state(formula, graph["object_symbols"])
        node["comparison_state"] = node["region_formula"]
        node["region_basis"] = deepcopy(bases[variants[0]["id"]])
        node["merge_scope"] = sorted({argument for term in formula for argument in term[2]})
        node["initial"] = any(variant["initial"] for variant in variants)
        node["terminal"] = any(variant["terminal"] for variant in variants)
        node["additional_outcome"] = any(variant.get("additional_outcome", False) for variant in variants)
        node["task_ids"] = sorted({task for variant in variants for task in variant["task_ids"]})
        node["occurrences"] = [dict(occurrence, original_node=variant["label"])
                               for variant in variants for occurrence in variant["occurrences"]]
        node["original_node_ids"] = [variant["id"] for variant in variants]
        node["state_variants"] = [
            {**deepcopy(variant), "compared_state": node["region_formula"],
             "region_formula": node["region_formula"], "region_basis": deepcopy(bases[variant["id"]])}
            for variant in variants]
        node["refinement_merge"] = False
        for variant in variants:
            node_mapping[variant["id"]] = node["id"]
        regions[node["id"]] = formula
        nodes.append(node)

    edges = deepcopy(graph["edges"])
    edge_groups = []
    operator_groups = {}
    for edge in edges:
        edge["original_source"], edge["original_target"] = edge["source"], edge["target"]
        edge["source"], edge["target"] = node_mapping[edge["source"]], node_mapping[edge["target"]]
        category = "expected" if edge.get("outcome_id", "expected") == "expected" else "additional"
        key = (edge["source"], edge["target"], literals(edge["precondition"], symbols),
               literals(edge["effect"], symbols), category)
        if key not in operator_groups:
            operator_groups[key] = len(edge_groups)
            edge_groups.append({"id": len(edge_groups), "source": edge["source"], "target": edge["target"],
                                "representative_edge_id": edge["id"], "edge_ids": [],
                                "task_ids": [], "outcome_ids": [], "outcome_category": category,
                                "precondition": edge["precondition"], "effect": edge["effect"],
                                "instruction": edge["step"]["instruction"], "instructions": [],
                                "occurrences": [], "refinement_merge": False})
        group_id = operator_groups[key]
        edge["merge_group_id"] = group_id
        group = edge_groups[group_id]
        group["edge_ids"].append(edge["id"])
        for field, value in (("task_ids", edge["task_id"]),
                             ("outcome_ids", edge.get("outcome_id", "expected")),
                             ("instructions", edge["step"]["instruction"])):
            if value not in group[field]:
                group[field].append(value)
        group["occurrences"].append({"edge_id": edge["id"], "task_id": edge["task_id"],
                                     "path_id": edge["path_id"], "step": edge["step"]["index"],
                                     "outcome_id": edge.get("outcome_id", "expected"),
                                     "instruction": edge["step"]["instruction"]})
    relations = build_subset_relations(regions, graph["object_symbols"],
                                       {node["id"]: node["task_ids"] for node in nodes})
    return {"nodes": nodes, "edges": edges, "edge_groups": edge_groups,
            "subset_relations": relations,
            "stats": {"original_nodes": len(graph["nodes"]), "merged_nodes": len(nodes),
                      "original_edges": len(edges), "merged_edges": len(edge_groups),
                      "shared_operator_groups": sum(len(group["edge_ids"]) > 1 for group in edge_groups),
                      "cross_task_operator_groups": sum(len(group["task_ids"]) > 1 for group in edge_groups),
                      "additional_outcome_edges": sum(edge.get("outcome_id", "expected") != "expected" for edge in edges),
                      "node_refinement_groups": 0, "edge_refinement_groups": 0,
                      "subset_relations": len(relations),
                      "direct_subset_relations": sum(relation["direct"] for relation in relations),
                      "cross_task_subset_relations": sum(relation["cross_task"] for relation in relations)}}
