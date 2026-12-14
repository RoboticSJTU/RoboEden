"""Run Sequence on a pinned Imagine catalog without regenerating tasks or observations."""
import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from roboeden.stages.task_imagination.proposal.observation import read_packet
from roboeden.stages.task_imagination.proposal.reconstruction import file_hash
from roboeden.stages.task_imagination.proposal.requests import build_joint_prompt
from roboeden.stages.task_imagination.proposal.validation import adapt_joint_response, validate_joint_records
from roboeden.stages.task_imagination.infra.artifacts import write_json
from roboeden.stages.task_imagination.infra.model_config import CONFIG, add_model_options, load_models
from roboeden.stages.task_imagination.infra.model_request import request_json, materialize_response
from roboeden.stages.task_imagination.infra.run_record import invocation
from roboeden.stages.task_imagination.reporting.graphs import render_graphs
from .rerun_imagine import checksums, snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/task_design/baselines/current"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--task", action="append", help="Limit a smoke run to named baseline tasks")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay", type=Path, help="Rebuild a graph from a sealed Sequence run; never call a model")
    add_model_options(parser)
    args=parser.parse_args(argv)
    base=args.baseline.resolve(strict=True)
    manifest=json.loads((base/"manifest.json").read_bytes())
    cat=manifest["catalog"]
    if file_hash(base/cat["path"]) != cat["sha256"]:
        raise ValueError("Baseline catalog changed")
    row=next((r for r in manifest["scenes"] if r["scene_id"] == args.scene), None)
    if row is None:
        parser.error("Unknown baseline scene")
    entry=row["artifacts"]["tasks"]
    source=(base/entry["path"]).resolve(strict=True)
    archive=source.parent.parent
    checksum=row["artifacts"]["archive_checksums"]
    sums=base/checksum["path"]
    if file_hash(sums)!=checksum["sha256"] or checksums(archive)!=json.loads(sums.read_bytes()) or file_hash(source)!=entry["sha256"]:
        raise ValueError("Baseline experiment evidence changed")
    scene,=json.loads(source.read_bytes())
    if scene not in json.loads((base/cat["path"]).read_bytes()):
        raise ValueError("Baseline catalog differs from scene")
    if args.task:
        scene["tasks"]=[t for t in scene["tasks"] if t["name"] in args.task]
        if len(scene["tasks"])!=len(args.task):
            parser.error("Unknown or duplicated task selector")
    sid=args.scene
    observations=source.parent/"observations"
    views,status,config=read_packet(observations/sid)
    model=load_models(args.model_config,model=args.model,reasoning_effort=args.reasoning_effort)["joint_generation"]
    out=args.output or Path("runs/task_design/sequence")/uuid4().hex
    if out.resolve().is_relative_to(base.parent) or out.resolve().is_relative_to(archive):
        raise ValueError("Sequence output must not touch the baseline or its source archive")
    out.mkdir(parents=True,exist_ok=False)
    print("RUN",out,flush=True)
    try:
        with invocation(out/"invocations",baseline=manifest["baseline"],catalog_sha256=cat["sha256"],
                        scene_id=sid,replay=str(args.replay) if args.replay else None,task_names=[t["name"] for t in scene["tasks"]],model=model) as run:
            snapshot(out/"source.zip")
            shutil.copyfile(args.model_config or CONFIG, out/"model-policy.toml")
            write_json(out/"tasks.json",[scene])
            folder=out/"joint_generation"/sid
            prompt=build_joint_prompt(sid,scene["tasks"],config,status)
            if args.replay:
                old=args.replay.resolve(strict=True)
                if checksums(old) != json.loads((old/"sha256.json").read_bytes()):
                    raise ValueError("Sequence replay archive changed")
                retained=old/"joint_generation"/sid
                if not (retained/"response.json").is_file():
                    raise ValueError("No completed Sequence model receipt to replay")
                shutil.copytree(retained,folder)
            result=request_json(prompt,views,folder,max_tokens=49152,timeout=900,**model)
            # The raw final assistant message is a receipt, not the compiled scene.
            saved=json.loads((folder/"response.json").read_bytes())
            raw=(folder/"response.raw.txt").read_text()
            events=[json.loads(line) for line in (folder/"conversation.jsonl").read_text().splitlines()]
            if (materialize_response(prompt,json.loads(raw),saved)!=result
                    or events[-1]["event"]!="request_completed"
                    or [e["text"] for e in events if e["event"]=="assistant"][-1]!=raw):
                raise ValueError("Sequence transcript differs from the checked result")
            records=adapt_joint_response(sid,scene["tasks"],scene["entities"],result)
            report=validate_joint_records(records,result,scene["entities"])
            write_json(out/"validation.json",{sid:report})
            write_json(out/"decompositions.json",records)
            if not report["valid"]:
                raise ValueError("Sequence failed downstream validation")
            render_graphs(records,[scene],{sid:result},{sid:report},SimpleNamespace(output=out,images=observations),report_kind="sequence")
            run.update(status="completed")
    finally:
        write_json(out/"sha256.json",checksums(out))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
