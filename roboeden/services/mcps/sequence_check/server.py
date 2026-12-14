"""Validate a Sequence draft against host-bound tasks and scene IDs."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from roboeden.stages.task_imagination.proposal.sequence_contract import DraftError, compile_draft
from roboeden.stages.task_imagination.infra.artifacts import digest

SERVER = "sequence-check"
TOOL = "check_sequence"


def create_server(scope, record):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    server = FastMCP(SERVER)

    @server.tool(structured_output=False, annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def check_sequence(draft: dict) -> str:
        """Check the entire scene draft. Fix field errors and resubmit. After success return the receipt only."""
        try:
            result = compile_draft(draft, scope)
            receipt = {"ok": True, "sequence_sha256": digest(result)}
        except DraftError as error:
            receipt = {"ok": False, **error.issue}
        record({"draft": draft, **receipt})
        return json.dumps(receipt)

    return server


def materialize(scope, acknowledgment, checks):
    if not checks or not checks[-1].get("ok"):
        raise ValueError("Missing successful Sequence MCP check")
    result = compile_draft(checks[-1]["draft"], scope)
    receipt = {"ok": True, "sequence_sha256": digest(result)}
    if acknowledgment != receipt or checks[-1]["sequence_sha256"] != receipt["sequence_sha256"]:
        raise ValueError("Sequence receipt mismatch")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--inventory",type=Path,required=True)
    parser.add_argument("--checks",type=Path,required=True)
    args=parser.parse_args()
    def record(entry):
        with args.checks.open("a") as stream:
            stream.write(json.dumps(entry)+"\n")
    create_server(json.loads(args.inventory.read_text()),record).run(transport="stdio")
