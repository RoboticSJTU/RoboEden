"""Canonical manipulation entities grounded in simulator joint/body links."""

from collections import defaultdict


def manipulation_aliases(entities):
    candidates = defaultdict(set)
    for entity in entities:
        by_body = defaultdict(list)
        for joint in entity.get("joints", []):
            if joint.get("body") and joint.get("name"):
                by_body[joint["body"]].append(joint)
        for body, joints in by_body.items():
            if len(joints) != 1:
                continue
            joint = joints[0]
            if joint.get("type") == "free" and entity.get("root_mobility") == "free_body":
                canonical = entity["name"]
                candidates[body].add(canonical)
            elif joint.get("type") in {"slide", "hinge", "prismatic", "revolute", "continuous"}:
                canonical = body
            else:
                continue
            candidates[joint["name"]].add(canonical)
    return {alias: next(iter(targets)) for alias, targets in sorted(candidates.items())
            if len(targets) == 1 and alias not in targets}


def allowed_ids(entities):
    identifiers = {entity["name"] for entity in entities}
    for entity in entities:
        for item in [*entity.get("joints", []), *entity.get("asset_regions", []),
                     *entity.get("links", [])]:
            identifiers.update(item[key] for key in ("name", "body") if item.get(key))
    return identifiers
