#!/usr/bin/env python3
"""Run auditable landscape refinements with exact angular geometry reuse."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_nuclear_landscape import ROOT, prepare, read, write


def worker(source, config, cache_directory):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(source / "src"))
    from threadpoolctl import threadpool_limits
    from nuclear_landscape_geometry_cache import install
    from finite_nucleus.configuration import main

    stats = install(source, cache_directory)
    stats["adapter_sha256"] = hashlib.sha256(Path(__file__).with_name("nuclear_landscape_geometry_cache.py").read_bytes()).hexdigest()
    directory = Path(read(config)["output"]["directory"])
    sys.argv = [str(source / "run.py"), str(config)]
    try:
        with threadpool_limits(limits=1):
            return main()
    finally:
        write(directory / "angular_cache.json", stats)


def run_case(case, source, output, cache_directory):
    directory = Path(case["directory"])
    if (directory / "status.json").exists():
        status = read(directory / "status.json")
        return dict(case=case["case"], success=bool(status.get("success")), existing=True)
    if directory.exists() and any(directory.iterdir()):
        return dict(case=case["case"], success=False, error="Existing incomplete run preserved")
    log = output / "logs" / (case["case"] + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
            "--source-root", str(source), "--config", case["input"], "--geometry-cache", str(cache_directory)],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    result = dict(case=case["case"], success=process.returncode == 0, exit_code=process.returncode,
                  elapsed_seconds=time.monotonic()-start)
    if not result["success"] and (directory / "status.json").exists():
        result["error"] = read(directory / "status.json").get("error")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", default=[])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shells", type=int, default=12)
    parser.add_argument("--kappa-max", type=int, default=5)
    parser.add_argument("--spacing", type=float, default=.16)
    parser.add_argument("--radius", type=float, default=24.)
    parser.add_argument("--b-scale", type=float, default=1.)
    parser.add_argument("--geometry-cache", type=Path, default=ROOT / ".scratch/landscape-angular-cache")
    parser.add_argument("--solver-overrides", type=Path)
    parser.add_argument("--restart-study", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.source_root.resolve(), args.config.resolve(), args.geometry_cache.resolve())
    if args.output is None or args.workers < 1:
        parser.error("An output and a positive worker count are required")
    existing = (args.output / "study.json").exists()
    study = prepare(args)
    if not existing:
        overrides = read(args.solver_overrides) if args.solver_overrides else {}
        study["numerical_overrides"] = overrides
        study["restart_study"] = str(args.restart_study.resolve()) if args.restart_study else None
        study["angular_cache"] = dict(directory=str(args.geometry_cache.resolve()),
            scope="exact density-independent angular tensors; keyed by all solver Python sources",
            adapter_sha256=hashlib.sha256(Path(__file__).with_name("nuclear_landscape_geometry_cache.py").read_bytes()).hexdigest())
        study["followup_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        for case in study["cases"]:
            config = read(Path(case["input"]))
            config["solver"].update(overrides)
            if args.restart_study:
                checkpoint = args.restart_study.resolve() / "runs" / case["case"] / "state.npz"
                if not checkpoint.is_file():
                    raise ValueError("Missing restart: " + str(checkpoint))
                config["solver"]["restart_file"] = str(checkpoint)
                case["restart_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            write(Path(case["input"]), config)
            case["input_sha256"] = hashlib.sha256(Path(case["input"]).read_bytes()).hexdigest()
        write(args.output / "study.json", study)
    if args.prepare_only:
        print(f"Prepared {len(study['cases'])} cases", flush=True)
        return 0
    statuses = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_case, case, args.source_root.resolve(), args.output.resolve(),
                                   args.geometry_cache.resolve()) for case in study["cases"]]
        for future in as_completed(futures):
            result = future.result()
            statuses.append(result)
            write(args.output / "batch_status.json", statuses)
            print(json.dumps({"completed": len(statuses), "total": len(futures), **result}), flush=True)
    return 0 if all(s["success"] for s in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
