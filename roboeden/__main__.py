import argparse
import json
import sys
import uuid
from .cli.core import DEFAULT, PHASES, SCENES, atomic, settings, settings_file, validate


def main():
    p = argparse.ArgumentParser(prog="roboeden")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configure")
    for k in DEFAULT:
        c.add_argument("--" + k.replace("_", "-"))
    q = sub.add_parser("plan", help="Deployment with RoboEden or RoboEden-online")
    q.add_argument("--scene", choices=SCENES, required=True)
    q.add_argument("--method", choices=["learned", "online"], default="learned")
    q.add_argument("--pack")
    q.add_argument("--task", required=True)
    q.add_argument("--seconds", type=int, default=900, help="Planner wall-clock limit in seconds")
    q.add_argument("--id")
    l = sub.add_parser("learn", help="Observe & replicate, imagine tasks and learn skills")
    l.add_argument("--scene", choices=SCENES, required=True)
    l.add_argument("--id", required=True)
    l.add_argument("--seats", type=int, choices=[1, 2, 3], default=1)
    mode = l.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument(
        "--phase", choices=PHASES
    )
    v = sub.add_parser("studio")
    v.add_argument("--port", type=int, default=8765)
    sub.add_parser("doctor")
    args = p.parse_args()
    from .cli.core import env
    import os

    sys.path[:0] = env()["PYTHONPATH"].split(os.pathsep)
    if args.cmd == "learn":
        from .cli.learn import learn

        print(learn(args.scene, args.id, args.phase or "all", args.seats))
        return
    if args.cmd == "studio":
        from .cli.studio import serve

        serve(args.port)
        return
    if args.cmd == "doctor":
        from .cli.doctor import check

        check()
        return
    if args.cmd == "configure":
        new = {k: v for k, v in vars(args).items() if k in DEFAULT and v is not None}
        cfg = validate({**settings(), **new})
        if new:
            atomic(settings_file(), cfg)
        print(json.dumps(cfg, indent=2))
    elif args.cmd == "plan":
        from .cli.plan import run

        print(
            run(
                args.scene,
                args.method,
                args.task,
                args.id or uuid.uuid4().hex[:12],
                pack=args.pack,
                seconds=args.seconds,
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as e:
        sys.exit(str(e))
