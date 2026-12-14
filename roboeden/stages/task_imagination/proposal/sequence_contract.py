"""Compile a scene-bound Sequence draft into its deterministic public contract."""

import hashlib
import re

from roboeden.stages.task_imagination.task_graph.predicates import apply_effect, declarations, expression, literals, parse_expression
from .validation import _forbidden


class DraftError(ValueError):
    def __init__(self, code, field, value=None):
        self.issue = dict(code=code, field=field)
        if value is not None:
            self.issue["value"] = value
        super().__init__(str(self.issue))


def shape(value, fields, path):
    if not isinstance(value, dict) or set(value) != set(fields.split()):
        raise DraftError("expected_fields", path, fields.split())


def array(value, path):
    if not isinstance(value, list):
        raise DraftError("expected_array", path)
    return value


def object_symbols(ids):
    """Collision-safe PDDL names assigned against the whole bound inventory."""
    result, taken = {}, set()
    for name in sorted(ids):
        stem = re.sub("[^a-z0-9-]", "-", name.lower())
        symbol = stem if re.match("[a-z]", stem) else "obj-" + stem
        while symbol in taken:
            symbol += "-" + hashlib.sha256(name.encode()).hexdigest()[:12]
        result[name] = symbol
        taken.add(symbol)
    return result


def compile_draft(draft, scope):
    shape(draft, "predicates initial_state tasks equivalent_task_groups", "$")
    symbols = object_symbols(scope["reference_ids"])
    used = set()
    decls = array(draft["predicates"], "predicates")
    try:
        arities = declarations([{"declaration": x} for x in decls])
    except (TypeError, ValueError) as exc:
        raise DraftError("invalid_declaration", "predicates", str(exc)) from exc
    if (any(_forbidden(p) or p in {"and","not","or","exists","forall","when"} for p in arities)
            or arities.get("held", 1) != 1):
        raise DraftError("invalid_predicate", "predicates")

    def ref(name, field):
        if not isinstance(name, str) or name not in symbols:
            raise DraftError("unknown_object", field, name)
        used.add(name)
        return symbols[name]

    def facts(value, field):
        try:
            if not isinstance(value, str) or not re.match(r"^\s*\(and(?=[\s)])", value):
                raise ValueError("Expected (and ...)")
            # Preserve case-sensitive scene IDs. Only predicate/operator tokens are lowercased by the parser.
            tokens = re.findall(r"\(|\)|[^\s()]+", value)
            for i in range(1, len(tokens)):
                if tokens[i] not in ("(", ")") and tokens[i-1] != "(":
                    tokens[i] = ref(tokens[i], field)
            parsed = literals(" ".join(tokens), {s:s for s in symbols.values()})
            for _, p, args in parsed:
                if arities.get(p) != len(args):
                    raise DraftError("undeclared_predicate_or_arity", field, p)
            return parsed
        except DraftError:
            raise
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise DraftError("invalid_expression", field, str(exc)) from exc

    def occupancy(state, field):
        if sum(1 for sign, p, _ in state if sign and p == "held") > 1:
            raise DraftError("single_gripper_occupancy", field)

    initial = facts(draft["initial_state"], "initial_state")
    occupancy(initial, "initial_state")
    tasks = []
    for i, task in enumerate(array(draft["tasks"], "tasks")):
        f = f"tasks[{i}]"
        shape(task, "task_name required_initial_facts feasible paths", f)
        if i >= len(scope["task_names"]) or task["task_name"] != scope["task_names"][i]:
            raise DraftError("task_identity_or_order", f+".task_name")
        subset = facts(task["required_initial_facts"], f+".required_initial_facts")
        if not subset <= initial:
            raise DraftError("not_in_initial_state", f+".required_initial_facts", expression(subset-initial))
        paths = array(task["paths"], f+".paths")
        if type(task["feasible"]) is not bool or task["feasible"] != bool(paths):
            raise DraftError("inconsistent_feasibility", f+".paths")
        compiled = []
        for j, path in enumerate(paths):
            g=f"{f}.paths[{j}]"
            shape(path, "atomic_steps", g)
            state, inherited, steps = initial, initial, []
            for k, step in enumerate(array(path["atomic_steps"], g+".atomic_steps")):
                h=f"{g}.atomic_steps[{k}]"
                shape(step, "instruction object_ids precondition effect", h)
                if not isinstance(step["instruction"], str) or not step["instruction"].strip():
                    raise DraftError("empty_instruction", h+".instruction")
                ids=array(step["object_ids"], h+".object_ids")
                for name in ids:
                    ref(name, h+".object_ids")
                if len(set(ids)) != len(ids):
                    raise DraftError("duplicate_object", h+".object_ids")
                pre=facts(step["precondition"], h+".precondition")
                eff=facts(step["effect"], h+".effect")
                if not pre <= state:
                    raise DraftError("unmet_precondition", h+".precondition", expression(pre-state))
                removed = {(True,p,a) for pos,p,a in eff if not pos}
                if not removed <= state:
                    raise DraftError("unestablished_deletion", h+".effect", expression(removed-state))
                missing = ((pre | removed) & inherited) - subset
                if missing:
                    raise DraftError("missing_initial_dependency", f+".required_initial_facts", expression(missing))
                # Reasserting an inherited fact must not launder its provenance.
                inherited = inherited - {(not pos,p,a) for pos,p,a in eff}
                state=apply_effect(state,eff)
                occupancy(state,h+".effect")
                steps.append(dict(index=k+1, instruction=step["instruction"], object_ids=ids,
                                  precondition=expression(pre), effect=expression(eff), state_after=expression(state)))
            if not steps and not subset:
                raise DraftError("empty_path_without_initial_goal", g)
            compiled.append(dict(path_id=f"path-{j+1}", atomic_steps=steps))
        tasks.append(dict(task_name=task["task_name"], required_initial_facts=expression(subset),
                          feasible=task["feasible"], paths=compiled))
    if len(tasks) != len(scope["task_names"]):
        raise DraftError("task_coverage", "tasks", scope["task_names"])
    groups = array(draft["equivalent_task_groups"], "equivalent_task_groups")
    seen=set()
    for i, group in enumerate(groups):
        f=f"equivalent_task_groups[{i}]"
        if (not isinstance(group,list) or len(group)<2 or not all(isinstance(n,str) for n in group)
                or len(set(group))!=len(group) or not set(group)<=set(scope["task_names"]) or seen.intersection(group)):
            raise DraftError("invalid_equivalence_group",f)
        seen.update(group)
    return dict(scene_id=scope["scene_id"], objects=[dict(simulator_id=n,pddl_name=symbols[n]) for n in sorted(used)],
                predicates=decls, initial_state=expression(initial), tasks=tasks, equivalent_task_groups=groups)


def structurally_matching_paths(result):
    """Report only symbolically identical action sequences, never infer semantic differences."""
    from itertools import combinations, product
    tasks = {t["task_name"]: t for t in result["tasks"]}
    matches = []
    def signature(path):
        return [(sorted(step["object_ids"]), step["precondition"], step["effect"], step["state_after"])
                for step in path["atomic_steps"]]
    for group in result["equivalent_task_groups"]:
        for left, right in combinations(group, 2):
            for a, b in product(tasks[left]["paths"], tasks[right]["paths"]):
                if signature(a) == signature(b):
                    matches.append(dict(left_task=left, left_path=a["path_id"], right_task=right, right_path=b["path_id"]))
    return matches
