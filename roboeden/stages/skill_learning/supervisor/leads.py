"""Natural-language-only lead handoff. The trusted desktop root is a trace relay, not a planner."""

import os
import shutil
import time

from . import handoff
from roboeden.stages.skill_learning.campaign.start import process_identity
from roboeden.stages.task_imagination.infra.model_config import codex_flags
from roboeden.stages.skill_learning.edge_io import read_json, write_atomic
from .events import lane
from . import relay as relay_process
from .contract import packet_ok
from .store import ROOT, save
from .resources import install_lease
from . import scene_edits
from roboeden.stages.skill_learning.practice.products import checkout


def dispatch(root, state, models):
    for jid, j in state["jobs"].items():
        if (root / "pause.request").exists() or (root / "drain.json").is_file():
            break
        run = lane(root, state, j)
        if j["status"] != "reserved":
            continue
        packet_ok(j["packet"])
        run.mkdir(parents=True, exist_ok=True)
        if "product_base" not in j:
            j["product_base"] = checkout(root, run)
        if (root/"runtime-pin").is_dir():
            write_atomic(run/"runtime-pin.json", {"source":os.path.relpath(root/"runtime-pin",ROOT)})
        packet = run / "assignment.json"
        if packet.exists() and read_json(packet) != j["packet"]:
            raise ValueError("Cannot overwrite a different assignment")
        write_atomic(packet, j["packet"])
        shutil.copyfile(ROOT / "roboeden/stages/skill_learning/practice/client.py", run / "supervisor_client.py")
        shutil.copyfile(
            ROOT / "roboeden/stages/skill_learning/practice/prompts/lead.md",
            run / "SUPERVISED-LEAD.md",
        )
        j["start_epoch"] = time.time()
        if state["simulation"]:
            j["status"] = "active"
            save(root, state, "mock_lead_ready", job=jid)
            continue
        config = read_json(root / state["scene"]["board"] / "dispatch-config.json")
        if "model_revision" not in j:
            source = (ROOT / config["bundle"]).resolve(strict=True)
            if not source.is_relative_to(ROOT / "runs/reconstruction") or source.name != "agent_bundle":
                raise ValueError("Invalid reconstruction delivery")
            scene_edits.checkout(root, state, j, run, source)
        install_lease(root, j, run)
        policy = root / "review-policy.json"
        if policy.exists():
            write_atomic(run / "review-policy.json", read_json(policy))
        # Persist intent BEFORE spawning. An ambiguous crash is investigated, never redispatched blindly.
        j["status"] = "launch_pending"
        folder = root / "relay-starts" / jid
        relay = handoff.prepare(folder, ROOT, run, config, j["packet"])
        exe = shutil.which("codex")
        if not exe:
            raise ValueError("Missing host Codex login runtime")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CODEX_THREAD_ID", "ROBOEDEN_STAGE", "ROBOEDEN_TRACE_RUN")
        }
        if (root / "runtime-pin").is_dir():
            env["ROBOEDEN_SUPERVISOR_RUNTIME"] = str(root / "runtime-pin")
        log = root / "launches" / (run.name + ".jsonl")
        log.parent.mkdir(exist_ok=True)
        argv = [exe,"-a","never","exec","--json","--ignore-user-config","-s","danger-full-access",
                *codex_flags(models["campaign_root"]),"-c","features.multi_agent=false","-c","web_search=disabled",
                "-C",str(ROOT),relay]
        relay_process.plan(folder, argv, log)
        save(root,state,"launch_intent",job=jid)
        process=relay_process.spawn(folder,ROOT,env)
        j.update(
            status="active", pid=process.pid, start_ticks=process_identity(process.pid)
        )
        save(root, state, "lead_started", job=jid)
