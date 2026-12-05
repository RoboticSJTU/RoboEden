import argparse
import json

from .config import discover


def main():
    parser = argparse.ArgumentParser(description="Native VAMP bindings for robot_configs")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Verify and list published models without compiling")
    listing.add_argument("--robot-configs")
    build_parser = commands.add_parser("build", help="Compile upstream Python bindings for all published models")
    for flag in ("robot-configs", "vamp-source", "vendor-dir", "eigen-include", "cache-dir"):
        build_parser.add_argument("--" + flag)
    build_parser.add_argument("--jobs", type=int, default=None,
                              help="Parallel compile jobs (default: CPU/memory budget, at most 4)")
    build_parser.add_argument("--optimization", choices=["0", "1", "2", "3"], default="1")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "list":
        print(json.dumps([s.identity() for s in discover(**args).values()], indent=2))
    else:
        from .motion_planning.build import build
        print(build(**args))


if __name__ == "__main__":
    main()
