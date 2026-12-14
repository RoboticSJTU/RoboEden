"""Natural-language packets and run-local evidence references."""

import re

from roboeden.stages.skill_learning.edge_io import digest as file_hash
from roboeden.stages.skill_learning.edge_io import inside


def text_action(text):
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > 2000
        or re.search(
            r"\(\s*(?:and|not|or|[\w-]+\s+[\w-]+)\b|:(?:action|precondition|effect|predicates)\b",
            text,
            re.I,
        )
    ):
        raise ValueError("Lead packet accepts only natural-language actions and tasks")
    return text


def packet_ok(packet):
    if (
        set(packet) != {"task", "sequence"}
        or not isinstance(packet["sequence"], list)
        or not packet["sequence"]
    ):
        raise ValueError("Invalid lead packet")
    for text in [packet["task"], *packet["sequence"]]:
        text_action(text)


def evidence(run, ref):
    if not isinstance(ref, dict) or set(ref) != {"file", "sha256"}:
        raise ValueError("Expected a run-local evidence reference and SHA-256")
    path = inside(run.resolve(), ref["file"])
    if not path.is_file() or file_hash(path) != ref["sha256"]:
        raise ValueError("Missing or changed evidence")
    return path
