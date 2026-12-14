"""Compare target-cloud results and CPU latency with a frozen reference module.

Each input has manifest.json with scenes (scene path, cases with name). Each
scene-basename directory contains observation.npz (cloud, eligible_indices);
each case-name subdirectory contains evaluation.npz (raw_indices). Run from any
directory; supplied paths resolve from the working directory. This benchmark
performs CPU geometry processing only.
"""

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np


def load_reference(path):
    spec = importlib.util.spec_from_file_location("target_cloud_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def summarize(samples):
    return dict(min_ms=float(np.min(samples) * 1000),
                median_ms=float(np.median(samples) * 1000),
                p95_ms=float(np.percentile(samples, 95) * 1000),
                max_ms=float(np.max(samples) * 1000))


def main():
    from roboeden_action_tools import target_cloud

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radii", type=float, nargs="+", default=[.02, .01])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reference-repeats", type=int, default=1)
    args = parser.parse_args()
    if min(args.repeats, args.reference_repeats) < 1:
        parser.error("Repeat counts must be positive")
    reference = load_reference(args.reference)
    rows = []
    for source in args.input:
        manifest = json.loads((source / "manifest.json").read_text())
        for scene in manifest["scenes"]:
            folder = source / Path(scene["scene"]).name
            with np.load(folder / "observation.npz") as saved:
                cloud, eligible = saved["cloud"], saved["eligible_indices"]
            for case in scene["cases"]:
                with np.load(folder / case["name"] / "evaluation.npz") as saved:
                    selected = saved["raw_indices"]
                for radius in args.radii:
                    options = target_cloud.TargetCloudOptions(radius, 8)
                    timings = {}
                    results = {}
                    for name, module, repeats in (
                            ("reference", reference, args.reference_repeats),
                            ("optimized", target_cloud, args.repeats)):
                        samples = []
                        resolved = module.TargetCloudOptions(**asdict(options))
                        for _ in range(repeats):
                            start = time.perf_counter()
                            result = module.refine_target_cloud(
                                cloud, selected, options=resolved, eligible_indices=eligible)
                            samples.append(time.perf_counter() - start)
                        timings[name] = dict(samples_s=samples, **summarize(samples))
                        results[name] = result
                    for key in ("keep_indices", "added_indices", "removed_indices"):
                        np.testing.assert_array_equal(getattr(results["optimized"], key),
                                                      getattr(results["reference"], key))
                    assert results["optimized"].diagnostics == results["reference"].diagnostics
                    row = dict(scene=folder.name, name=case["name"], options=asdict(options),
                               environment_points=len(cloud), exact_match=True, timings=timings,
                               diagnostics=results["optimized"].diagnostics,
                               membership_sha256=hashlib.sha256(
                                   results["optimized"].keep_indices.tobytes()).hexdigest())
                    rows.append(row)
                    print(folder.name, case["name"], radius,
                          "exact match; median ms:",
                          {k: round(v["median_ms"], 3) for k, v in timings.items()}, flush=True)
    summary = []
    for radius in args.radii:
        selected = [row for row in rows if row["options"]["radius_m"] == radius]
        summary.append(dict(radius_m=radius, cases=len(selected), exact_match=True,
                            timings={name: summarize([value for row in selected
                                     for value in row["timings"][name]["samples_s"]])
                                     for name in ("reference", "optimized")}))
    evidence = dict(method="Uncached full refinement, including input validation and deduplication; "
                    "reference first per case, repeated optimized measurements; no inference or I/O timed.",
                    reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                    optimized_sha256=hashlib.sha256(Path(target_cloud.__file__).read_bytes()).hexdigest(),
                    numpy_version=np.__version__, summary=summary, cases=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
