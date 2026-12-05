"""Prepare and start an isolated Stage 3 scene campaign and its live feedback page."""

import argparse
from collections import defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
import os
from pathlib import Path
import re
from secrets import token_urlsafe
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from ..design.handoff import exclusions, handoff_scene, satisfied_paths
from ..graph.coverage import action_key, covered_sequences
from ..design.task_text import instruction
from ..infra.model_config import EFFORTS, add_model_options, codex_flags, load_models
from .assignment import route_contracts
from .queue import live_ranking
from ..stage3_edge_io import digest, inside, mirror_cases, read_json, write_atomic


REPOSITORY = Path(__file__).resolve().parents[3]


def local_path(value, parent, *, exists=True):
    path = value.resolve(strict=exists)
    if not path.is_relative_to(parent.resolve()) or path == parent.resolve():
        raise ValueError(f"Expected a path under {parent}")
    return path


def original_routes(graph):
    indexed = defaultdict(list)
    for edge in graph["edges"]:
        if edge.get("outcome_id", "expected") == "expected":
            indexed[edge["task_id"], edge["path_id"]].append(edge)
    routes = []
    for task in graph["tasks"]:
        verification = task["verification"]
        if task.get("feasible") is False or not verification.get("valid") or satisfied_paths(task):
            continue
        verified = {item["path_id"] for item in verification["paths"]
                    if item.get("valid") and item.get("connected") is not False
                    and item.get("provenance_valid") is not False}
        paths = sorted((path for path in task["paths"] if path.get("complete", "required_initial_facts" in task and task.get("feasible")) and path["path_id"] in verified),
                       key=lambda path: (len(path["atomic_steps"]), path["path_id"]))
        for path in paths:
            edges = sorted(indexed[task["id"], path["path_id"]], key=lambda edge: edge["step"]["index"])
            if (not edges or [edge["step"] for edge in edges] != path["atomic_steps"]
                    or any(left["target"] != right["source"] for left, right in zip(edges, edges[1:]))):
                continue
            terminal = edges[-1]["target"]
            routes.append(dict(task=task["name"], terminal=terminal, representative_terminal=terminal,
                               original_action_count=len(edges), witness=[
                                   {"action": True, "edge_id": edge["id"], "from": edge["source"], "to": edge["target"]}
                                   for edge in edges]))
            break
    return dict(scene_id=graph["scene_id"], status="verified_original_paths", task_terminals=routes,
                retained_edges=[])


def classify(graph, supplied):
    edges = {edge["id"]: edge for edge in graph["edges"]}
    if supplied:
        rows = [{**row, "edge_id": int(str(row["edge_id"]).removeprefix("E"))} for row in read_json(supplied)]
    else:
        rows = []
        for group in graph["region_graph"]["edge_groups"]:
            reference = edges[group.get("representative_edge_id", group["edge_ids"][0])]
            step = reference["step"]
            for edge in group["edge_ids"]:
                rows.append(dict(edge_id=edge, category=step["instruction"],
                                 detail=", ".join(step["object_ids"]) or "No bound objects"))
    if len(rows) != len(edges) or {row["edge_id"] for row in rows} != set(edges):
        raise ValueError("Action classes must cover every raw graph edge exactly once")
    if any(not all(isinstance(row.get(key), str) and row[key].strip() for key in ("category", "detail"))
           for row in rows):
        raise ValueError("Each action class requires a nonempty category and detail")
    return rows


def handoff_routes(pruning, excluded):
    """Remove whole tasks, including supplied witnesses and alternate methods."""
    if not excluded:
        return pruning
    proofs = [p for p in pruning["task_terminals"] if p["task"] not in excluded]
    representatives = {p["terminal"] for p in proofs if p.get("representative_terminal", p["terminal"]) == p["terminal"]}
    lost = {p["terminal"] for p in pruning["task_terminals"] if p["task"] in excluded} - representatives
    return {**pruning, "task_terminals": [
        {**p, "representative_terminal": p["terminal"]} if p.get("representative_terminal") in lost else p
        for p in proofs]}


def candidates(graph, pruning, classes, version):
    if pruning["scene_id"] != graph["scene_id"]:
        raise ValueError("The route witnesses describe a different scene")
    raw = {edge["id"]: edge for edge in graph["edges"]}
    canonical = {edge: arc["edge_ids"][0] for arc in pruning.get("retained_edges", ())
                 if arc.get("edge_ids") for edge in arc["edge_ids"]}
    tasks = {task["name"]: task for task in graph["tasks"]}
    targets = defaultdict(list)
    for proof in handoff_routes(pruning, exclusions(graph))["task_terminals"]:
        if not proof.get("witness"):
            raise ValueError(f"No complete witness for {proof['task']}")
        targets[proof.get("representative_terminal", proof["terminal"])].append(proof)

    result = []
    for terminal, group in sorted(targets.items()):
        representative = min((proof for proof in group if proof["terminal"] == terminal),
                             key=lambda proof: (proof.get("original_action_count", 0), proof["task"]), default=None)
        if representative is None:
            raise ValueError(f"No witness reaches the selected representative terminal {terminal}")
        task = tasks[representative["task"]]
        witness = representative["witness"]
        if any(left["to"] != right["from"] for left, right in zip(witness, witness[1:])):
            raise ValueError(f"Disconnected witness for {task['name']}")
        actions = []
        for arc in witness:
            if arc["action"]:
                edge = raw[arc["edge_id"]]
                if (arc["from"], arc["to"]) != (edge["source"], edge["target"]):
                    raise ValueError(f"Witness disagrees with graph edge E{edge['id']}")
                step = edge["step"]
                actions.append(dict(id=canonical.get(edge["id"], edge["id"]), raw_id=edge["id"],
                                    text=step["instruction"], objects=step["object_ids"]))
        if not actions:
            continue
        entry = dict(name=task["name"], title=instruction(task, language="zh") or instruction(task), terminal=terminal,
                     path=list(dict.fromkeys(action["id"] for action in actions)), actions=actions,
                     covers=sorted(proof["task"] for proof in group), witness=witness)
        route_contracts(dict(graph=graph, version=version, classes=classes), entry, witness, reason="Campaign validation")
        result.append(entry)
    if not result or len({row["name"] for row in result}) != len(result):
        raise ValueError("A campaign needs distinct tasks with complete development routes")
    return result


def initial_order(board, path, entries, assignments, excluded=()):
    if path is None:
        return
    available = {entry["name"]: set(entry["path"]) for entry in entries}
    reserved, choices = set(), []
    for row in read_json(path)["choices"]:
        task = row["task"]
        if task in excluded:
            continue
        reason = row.get("reason") or row.get("reason_zh")
        check = row.get("first_step_check") or row.get("first_step_check_zh")
        if task not in available or not available[task].isdisjoint(reserved) or not reason or not check:
            raise ValueError("Initial choices must be available, disjoint and have source checks")
        reserved.update(available.pop(task))
        choices.append(dict(task=task, reason=reason, first_step_check=check))
    ranking = live_ranking(board, {}, assignments)
    key = ranking["ranking_input_sha256"]
    write_atomic(board / "model-replans" / f"{key}.json", dict(
        graph_version=ranking["graph_version"], ranking_input_sha256=key, choices=choices))


def init_campaign(args):
    board = local_path(args.board, REPOSITORY / "runs/task_design", exists=False)
    if board.exists() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", board.name):
        raise ValueError("Choose an unused campaign directory with a simple name")
    bundle = local_path(args.bundle, REPOSITORY / "runs/reconstruction")
    agent_config = args.agent_config.resolve(strict=True)
    graph, = [item for item in read_json(args.design / "state_graphs.json") if item["scene_id"] == args.scene]
    bundle_info = read_json(bundle / "bundle.json")
    scene_path = inside(bundle, bundle_info["scene"])
    scene_hash = digest(scene_path)
    manifest_path = args.design / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    if manifest.get("scene_sha256", scene_hash) != scene_hash:
        raise ValueError("The scene package does not match the approved design manifest")
    if "agent_config_sha256" in manifest and manifest["agent_config_sha256"] != digest(agent_config):
        raise ValueError("The runtime configuration does not match the approved design manifest")
    default_pruning = args.design / "pruning-filtered.json"
    pruning_path = args.pruning or (default_pruning if default_pruning.is_file() else None)
    pruning = read_json(pruning_path) if pruning_path else original_routes(graph)
    excluded = exclusions(graph)
    pruning = handoff_routes(pruning, excluded)
    default_classes = args.design / "action-classes.json"
    classes = classify(graph, args.action_classes or (default_classes if default_classes.is_file() else None))
    obs_dir = (args.observations or args.design / "observations") / args.scene
    for name in ("agentview.png", "scene_config.json", "robot_status.json"):
        if not (obs_dir / name).is_file():
            raise ValueError(f"Missing scene observation input: {obs_dir / name}")
    catalog = args.design / "tasks.json"
    raw = args.design / "joint_generation" / args.scene
    assignments = dict(assigned=[], active_tasks=[], accepted_tasks=[], blocked_tasks=[], blocked_edges={},
                       reserved_edges=[])
    seats = [f"seat-{number}" for number in range(1, args.seats + 1)]
    board.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".campaign-", dir=board.parent) as folder:
        pending = Path(folder) / board.name
        pending.mkdir(mode=0o700)
        write_atomic(pending / "state_graphs.json", [graph])
        version = digest(pending / "state_graphs.json")
        entries = candidates(graph, pruning, classes, version)
        raw_edges = {edge["id"]: edge for edge in graph["edges"]}
        covered = covered_sequences({entry["name"]: [action_key(raw_edges[a["raw_id"]]) for a in entry["actions"]]
                                     for entry in entries})
        entries = [entry for entry in entries if entry["name"] not in covered]
        write_atomic(pending / "covered_sequences.json", covered)
        write_atomic(pending / "candidates.json", entries)
        write_atomic(pending / "pruning.json", pruning)
        write_atomic(pending / "action-classes.json", classes)
        write_atomic(pending / "assignments.json", assignments)
        write_atomic(pending / "campaign.json", dict(scene_id=args.scene, graph_version=version,
            experience_mode="all", experience_origin="imported" if args.experience_registry else "this_campaign_only",
            max_active_tasks=args.seats, priority_method="model_assisted_heuristic"))
        write_atomic(pending / "manifest.json", {**manifest, "scene_id": args.scene, "version_id": version,
                                                 "scene_sha256": scene_hash})
        write_atomic(pending / "gpu-tokens.json", {seat: token_urlsafe(32) for seat in seats})
        (pending / "bootstrap").mkdir()
        registry = pending / "experience_registry"
        registry.mkdir()
        if args.experience_registry:
            mirror_cases(args.experience_registry.resolve(strict=True), registry)
        shutil.copytree(obs_dir, pending / "observations" / args.scene)
        write_atomic(pending / "initially_satisfied.json", {args.scene: excluded})
        if catalog.is_file():
            write_atomic(pending / "tasks.json", [handoff_scene(s, excluded) for s in read_json(catalog)
                                                  if s["scene_id"] == args.scene])
        if raw.is_dir():
            shutil.copytree(raw, pending / "joint_generation" / args.scene)
        initial_order(pending, args.order, entries, assignments, set(excluded) | set(covered))
        write_atomic(pending / "dispatch-config.json", dict(
            run_prefix=board.name, bundle=str(bundle.relative_to(REPOSITORY)), agent_config=str(agent_config),
            pruning=str((board / "pruning.json").relative_to(REPOSITORY)),
            broker_status=str((board / "gpu/status.json").relative_to(REPOSITORY)),
            slots=[{"seat": seat} for seat in seats], review_seconds=600))
        pending.rename(board)
    return board


def process_identity(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
    except (OSError, IndexError):
        return None
    return fields[19] if fields[0] != "Z" else None


def running(service):
    return bool(service and service.get("start_ticks") and process_identity(service["pid"]) == service["start_ticks"])


def service_locked(path):
    if not path.is_file():
        return False
    with path.open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return True
    return False


def wait_for(test, process, name):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"{name} exited during startup. See its campaign service log.")
        if test():
            return
        time.sleep(0.2)
    raise RuntimeError(f"{name} did not become ready. See its campaign service log.")


def start_campaign(args):
    board = local_path(args.board, REPOSITORY / "runs/task_design")
    campaign = read_json(board / "campaign.json")
    config_path = board / "dispatch-config.json"
    config = read_json(config_path)
    selected = args.codex or config.get("codex_path") or shutil.which("codex")
    if not selected:
        raise ValueError("A complete host Codex installation is required")
    codex = Path(selected).resolve(strict=True)
    root_settings = load_models(args.model_config, model=args.developer_model or args.model,
                                reasoning_effort=args.developer_reasoning_effort or args.reasoning_effort)["campaign_root"]
    codex_command = [str(codex), "-a", "never", "exec", "--json", "--ignore-user-config",
                     "-s", "danger-full-access", *codex_flags(root_settings),
                     "-c", "features.multi_agent=false", "-c", "web_search=disabled"]
    runtime = os.environ.copy()
    for variable in ("CODEX_THREAD_ID", "ROBOEDEN_TRACE_RUN", "ROBOEDEN_STAGE"):
        runtime.pop(variable, None)
    runtime["PATH"] = os.pathsep.join((str(codex.parent), runtime.get("PATH", "")))
    services_path = board / "services.json"
    logs = board / "service-logs"
    logs.mkdir(exist_ok=True)
    (REPOSITORY / "runs/task_development").mkdir(exist_ok=True)
    with (board / "service.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        services = read_json(services_path) if services_path.is_file() else {}
        if running(services.get("dispatch")) and config.get("codex_command") != codex_command:
            raise ValueError("Pause the existing dispatcher before changing its Codex runtime or model")

        def ensure(name, argv):
            previous = services.get(name, {})
            if running(previous):
                if previous["argv"] != argv:
                    raise ValueError(f"{name} is running with different settings. See {services_path.name}.")
                return None
            with (logs / f"{name}.log").open("ab") as log:
                process = subprocess.Popen(
                    argv, cwd=REPOSITORY, env=runtime, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            services[name] = dict(pid=process.pid, start_ticks=process_identity(process.pid), argv=argv)
            write_atomic(services_path, services)
            return process

        if (board / "pause-continuous-dispatch.request").exists() or (board / "pause-feedback.request").exists():
            raise ValueError("Remove the campaign pause request when ready to resume")
        python = [sys.executable, "-B", "-u", "-m"]
        ready = board / "gpu/ready.json"
        port = read_json(ready)["port"] if ready.is_file() else 0
        previous = services.get("broker")
        from_before = ready.stat().st_mtime_ns if ready.is_file() else 0
        broker_argv = [*python, "support.task_design.stage3_runtime.gpu_lease", "serve",
                       "--tokens", str(board / "gpu-tokens.json"), "--state-dir", str(board / "gpu"),
                       "--port", str(port)]
        if running(previous):
            broker_argv = previous["argv"]
        broker = ensure("broker", broker_argv)
        wait_for(lambda: ready.is_file() and (broker is None or ready.stat().st_mtime_ns > from_before),
                 broker, "GPU broker")

        dashboard_argv = [*python, "support.task_design.live_progress", "--board", str(board), "--runs",
                          str(REPOSITORY / "runs/task_development"), "--output", str(board / "dashboard"),
                          "--bind", args.bind, "--port", str(args.port), "--enable-human-feedback"]
        if (board / "tasks.json").is_file():
            dashboard_argv += ["--catalog", str(board / "tasks.json")]
        dashboard = ensure("dashboard", dashboard_argv)
        url = f"http://{args.bind}:{args.port}/"
        opener = build_opener(ProxyHandler({}))

        def dashboard_ready():
            try:
                with opener.open(url, timeout=2) as response:
                    return response.status == 200 and response.headers.get("X-RoboEden-Campaign") == board.name
            except (OSError, URLError):
                return False

        wait_for(dashboard_ready, dashboard, "Dashboard")

        feedback = [*python, "support.task_design.watch_campaign", str(board),
                    "--image", str(board / "observations" / campaign["scene_id"] / "agentview.png")]
        if args.model_config is not None:
            feedback += ["--model-config", str(args.model_config.resolve(strict=True))]
        if args.model is not None:
            feedback += ["--model", args.model]
        if args.reasoning_effort is not None:
            feedback += ["--reasoning-effort", args.reasoning_effort]
        if args.model_request:
            feedback += ["--model-request", args.model_request]
        for name, filename in (("feedback", "watch.lock"), ("dispatch", "dispatch.lock")):
            if not running(services.get(name)) and service_locked(board / filename):
                raise RuntimeError(f"A separate {name} process already owns this campaign")
        feedback_process = ensure("feedback", feedback)
        wait_for(lambda: service_locked(board / "watch.lock"), feedback_process, "Feedback watcher")
        config["codex_path"] = str(codex)
        config["codex_command"] = codex_command
        write_atomic(config_path, config)
        dispatch = ensure("dispatch", [*python, "support.task_design.continuous_dispatch", str(board),
                                       "--config", str(config_path)])
        wait_for(lambda: service_locked(board / "dispatch.lock"), dispatch, "Dispatcher")
    return url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("init", help="Prepare a new campaign without launching development")
    prepare.add_argument("board", type=Path)
    prepare.add_argument("--scene", required=True)
    prepare.add_argument("--design", type=Path, required=True)
    prepare.add_argument("--observations", type=Path, help="Defaults to the design's derived observations")
    prepare.add_argument("--bundle", type=Path, required=True)
    prepare.add_argument("--agent-config", type=Path, required=True)
    prepare.add_argument("--pruning", type=Path)
    prepare.add_argument("--action-classes", type=Path)
    prepare.add_argument("--order", type=Path)
    prepare.add_argument("--experience-registry", type=Path)
    prepare.add_argument("--seats", type=int, choices=(1, 2, 3), default=1)
    start = commands.add_parser("start", help="Start the local broker, development, feedback and live page")
    start.add_argument("board", type=Path)
    start.add_argument("--supervisor-root", type=Path, help="Durable single-scene supervisor state and public dashboard")
    start.add_argument("--legacy-edge-campaign", action="store_true", help="Resume the old PDDL edge-contract workflow")
    add_model_options(start)
    start.add_argument("--developer-model")
    start.add_argument("--developer-reasoning-effort", choices=EFFORTS)
    start.add_argument("--model-request", metavar="MODULE:CALLABLE")
    start.add_argument("--codex", type=Path)
    start.add_argument("--foreground", action="store_true", help="Run the supervisor in this shell instead of a persistent user service")
    start.add_argument("--review-seconds", type=int, choices=range(60, 3601), metavar="SECONDS", default=600)
    start.add_argument("--bind", default="127.0.0.1")
    start.add_argument("--port", type=int, default=8082)
    args = parser.parse_args()
    try:
        if args.command == "init":
            print(init_campaign(args))
        elif not 1 <= args.port <= 65535 or args.bind == "0.0.0.0":
            parser.error("Use a concrete dashboard bind address and port")
        elif args.legacy_edge_campaign:
            if args.supervisor_root:
                parser.error("Legacy services own exactly one board")
            print(start_campaign(args))
        else:
            if any((args.model_request, args.codex, args.model, args.reasoning_effort,
                    args.developer_model, args.developer_reasoning_effort)):
                parser.error("Use --model-config for supervisor roles; legacy overrides require --legacy-edge-campaign")
            from ..supervisor.service import serve
            from ..supervisor.store import init
            board = local_path(args.board, REPOSITORY / "runs/task_design")
            root = local_path(args.supervisor_root or board.with_name(board.name+"-supervisor"),
                              REPOSITORY / "runs/task_design", exists=False)
            if not root.exists():
                init(root, board)
            state = read_json(root / "state.json")
            if state["simulation"] or (root/state["scene"]["board"]).resolve() != board:
                parser.error("Supervisor root belongs to a different scene or a simulation")
            if args.foreground:
                serve(root, args.model_config, args.bind, args.port, args.review_seconds)
            else:
                from ..supervisor.managed_service import start as managed_start
                print(managed_start(root, args.model_config, args.bind, args.port, args.review_seconds))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"Campaign setup failed: {error}\n")


if __name__ == "__main__":
    main()
