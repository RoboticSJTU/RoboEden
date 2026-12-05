"""Wait for new public prose without opening the robot endpoint or stepping the scene."""
import argparse
import json
from pathlib import Path
import time


def read_after(path, cursor=0, timeout=0, *, terminal=None):
    if cursor < 0 or timeout < 0:
        raise ValueError("A nonnegative byte cursor and wait duration are required")
    deadline = time.monotonic() + timeout
    while True:
        try:
            with Path(path).open("rb") as stream:
                if stream.seek(0, 2) < cursor:
                    raise ValueError("Dialogue truncated; inspect the current host before continuing")
                stream.seek(cursor)
                data = stream.read()
        except FileNotFoundError:
            if cursor:
                raise
            data = b""
        if terminal is not None and (end := terminal()):
            return {"cursor": cursor + len(data), "text": data.decode("utf-8"), "session": "ended",
                    "reason": end["reason"], "message": end["message"], "next": "End the demo chat turn now; do not poll or restart."}
        if data or time.monotonic() >= deadline:
            return {"cursor": cursor + len(data), "text": data.decode("utf-8")}
        time.sleep(min(.2, max(0, deadline - time.monotonic())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--until-release", action="store_true", help="Return a terminal result when this host session ends")
    args = parser.parse_args()
    terminal = None
    if args.until_release:
        from .capture_release import session_end
        public = args.path.parent.parent
        def terminal():
            try:
                ready = json.loads((public / 'bridge_ready.json').read_text())
            except FileNotFoundError:
                return None
            return session_end(public, ready.get('host_instance'))
    print(json.dumps(read_after(args.path, args.after, args.timeout, terminal=terminal), ensure_ascii=False))


if __name__ == "__main__":
    main()
