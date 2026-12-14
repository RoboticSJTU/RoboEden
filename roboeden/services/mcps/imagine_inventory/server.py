"""Scene-bound, read-only MCP for the Imagine agent; no simulator or model dependencies."""

from collections import Counter
import hashlib
import json
from pathlib import Path

SERVER = "imagine-inventory"
TOOL = "check_relevant_objects"


def fingerprint(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inspect_objects(by_task, inventory):
    issues = {}
    for task, refs in by_task.items():
        counts = Counter(refs)
        unknown = sorted(counts.keys() - inventory)
        duplicate = sorted(name for name, count in counts.items() if count > 1)
        if unknown or duplicate:
            issues[task] = {"unknown": unknown, "duplicate": duplicate}
    return {"ok": False, "issues": issues, "allowed_names": sorted(inventory)} if issues else {"ok": True}


def create_server(reference_ids, record):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    server = FastMCP(SERVER)
    inventory = frozenset(reference_ids)

    @server.tool(structured_output=False, annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def check_relevant_objects(by_task: dict[str, list[str]]) -> str:
        """Check a batch: map each task ID to its relevant_objects list. Use inventory object IDs or object__joint IDs for listed joints. Reports unknown and repeated IDs."""
        result = inspect_objects(by_task, inventory)
        record({"checked_sha256": fingerprint(by_task), "task_count": len(by_task), **result})
        return json.dumps(result, ensure_ascii=False)

    return server


def require_check(tasks, checks):
    if not isinstance(tasks, list):
        raise ValueError("Expected a task array after inventory check")
    if any(not isinstance(task, dict) or not isinstance(task.get("name"), str)
           or not isinstance(task.get("relevant_objects"), list) for task in tasks):
        raise ValueError("Each checked task needs a name and relevant_objects array")
    mapping = {task["name"]: task["relevant_objects"] for task in tasks}
    if (len(mapping) != len(tasks) or not checks or not checks[-1].get("ok")
            or checks[-1]["checked_sha256"] != fingerprint(mapping)):
        raise ValueError("Final task object lists do not match a successful inventory check")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--checks", required=True, type=Path)
    args = parser.parse_args()

    def record(entry):
        with args.checks.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    create_server(json.loads(args.inventory.read_text()), record).run(transport="stdio")
