"""Parse and apply grounded conjunctive state expressions."""

import re


def parse_expression(expression):
    roots, stack = [], []
    for token in re.findall(r"\(|\)|[^\s()]+", expression):
        if token == "(":
            node = []
            (stack[-1] if stack else roots).append(node)
            stack.append(node)
        elif token == ")":
            if not stack:
                raise ValueError("Unbalanced expression")
            stack.pop()
        elif stack:
            stack[-1].append(token.lower())
        else:
            raise ValueError("Text outside expression")
    if stack or len(roots) != 1:
        raise ValueError("Expected one balanced expression")
    return roots[0]


def literals(expression, objects):
    root = parse_expression(expression)
    nodes = root[1:] if root and root[0] == "and" else [root]
    result = set()
    for node in nodes:
        if not isinstance(node, list) or not node:
            raise ValueError("Expected literal")
        positive = node[0] != "not"
        atom = node if positive else node[1] if len(node) == 2 else None
        if not isinstance(atom, list) or not atom or not all(isinstance(value, str) for value in atom):
            raise ValueError("Expected grounded literal")
        if atom[0] in {"and", "not", "or", "exists", "forall", "when"}:
            raise ValueError("Unsupported connective")
        try:
            result.add((positive, atom[0], tuple(objects[arg] for arg in atom[1:])))
        except KeyError as error:
            raise ValueError(f"Unknown object {error}") from error
    if any((not sign, predicate, args) in result for sign, predicate, args in result):
        raise ValueError("Contradictory literals")
    return frozenset(result)


def apply_effect(state, effects):
    updated = set(state)
    for sign, predicate, arguments in effects:
        updated.discard((not sign, predicate, arguments))
        updated.add((sign, predicate, arguments))
    return frozenset(updated)


def expression(values):
    parts = []
    for positive, predicate, args in sorted(values):
        atom = "(" + " ".join((predicate, *args)) + ")"
        parts.append(atom if positive else f"(not {atom})")
    return "(and" + (" " + " ".join(parts) if parts else "") + ")"


def declarations(predicates):
    result = {}
    for item in predicates:
        declaration = parse_expression(item["declaration"])
        if not declaration or not all(isinstance(value, str) for value in declaration):
            raise ValueError("Invalid declaration")
        name, parameters = declaration[0], declaration[1:]
        if name in result or not re.fullmatch(r"[a-z][a-z0-9-]*", name):
            raise ValueError(f"Duplicate or invalid predicate: {name}")
        if len(set(parameters)) != len(parameters) or any(not re.fullmatch(r"\?[a-z][a-z0-9-]*", parameter) for parameter in parameters):
            raise ValueError(f"Invalid parameters: {declaration}")
        result[name] = len(parameters)
    return result
