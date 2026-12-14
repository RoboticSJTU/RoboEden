"""Preview the same messages used by support, without credentials, services, images or model calls."""

import argparse
import json
from pathlib import Path
import sys

from jinja2 import TemplateError

from roboeden.stages.task_imagination.proposal.requests import build_imagination_prompt, build_joint_prompt, build_revision_prompt
from roboeden.stages.task_imagination.proposal.observation import read_packet
from . import ROOT, render_prompt


DESIGN = {"design/imagination": build_imagination_prompt, "design/sequence": build_joint_prompt,
          "design/revision": build_revision_prompt}


def main(argv=None):
    templates = {path.relative_to(ROOT).as_posix().removesuffix(".md.j2"): path.relative_to(ROOT).as_posix()
                 for group in ("campaign", "stage3") for path in (ROOT / group).glob("*.md.j2")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=sorted(DESIGN.keys() | templates.keys()))
    parser.add_argument("--list", action="store_true", help="List supported request and handoff names")
    parser.add_argument("--context", help="JSON object of builder arguments or template fields; - reads stdin")
    parser.add_argument("--packet", type=Path, help="Preview imagination text from a prepared scene packet")
    args = parser.parse_args(argv)
    if args.packet and (args.context or args.name != "design/imagination"):
        parser.error("--packet is only for design/imagination and cannot be combined with --context")
    if args.list:
        print("\n".join(sorted(DESIGN.keys() | templates.keys())))
        return
    if not args.name:
        parser.error("Choose a name or --list")
    try:
        context = {} if not args.context else json.loads(
            sys.stdin.read() if args.context == "-" else Path(args.context).read_text(encoding="utf-8"))
        if not isinstance(context, dict):
            raise ValueError("Context must be a JSON object")
        if args.packet:
            _, status, config = read_packet(args.packet)
            context = dict(status=status, scene_config=config)
        if args.name in DESIGN:
            print(json.dumps(DESIGN[args.name](**context), ensure_ascii=False, indent=2))
        else:
            print(render_prompt(templates[args.name], **context))
    except (OSError, ValueError, TypeError, KeyError, TemplateError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
