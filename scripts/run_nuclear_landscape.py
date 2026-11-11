#!/usr/bin/env python3
"""Pinned-source spherical RHFB survey with separate successes and failures.

This driver computes even-even nuclei only. Finite oscillator-basis solutions
outside a drip line remain discretized states, not evidence of bound nuclei.
"""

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


ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = {2: "He", 4: "Be", 6: "C", 8: "O", 10: "Ne", 12: "Mg", 14: "Si",
           16: "S", 18: "Ar", 20: "Ca", 22: "Ti", 114: "Fl", 120: "Ubn", 126: "Ubh"}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def name(z, n):
    return f"{SYMBOLS.get(z, 'Z'+str(z))}{z+n}"


def configuration(z, n, directory, *, shells=10, kappa_max=4, spacing=.16, radius=24., b_scale=1.):
    if z % 2 or n % 2 or min(z, n) < 2:
        raise ValueError("Only positive even Z,N >= 2 are supported")
    c = {"schema_version": 1, "calculation": "rhfb", "solver": {
        "z": z, "n": n, "parameter_set": "PKA1", "shells": shells, "kappa_max": kappa_max,
        "spacing": spacing, "radius": radius, "backend": "python", "threads": 1,
        "fock_outer_workers": 1, "fock_acceleration": "auto", "scf": "anderson",
        "mixing": .3, "pairing_mixing": .45, "tolerance": 2e-5, "pairing_tolerance": 2e-5,
        "energy_tolerance": 1e-7, "number_tolerance": 2e-9, "max_iterations": 220,
        "pairing_force": "gogny_d1s", "pairing_strength": 1., "pairing_seed": 2.,
        "no_sea": "full", "checkpoint_interval": 20},
        "output": {"directory": str(directory.resolve()), "checkpoint": True, "profiles": True}}
    if b_scale != 1.:
        from math import sqrt
        c["solver"]["oscillator_length"] = b_scale * sqrt(197.3269804**2 / (938.9 * 41 * (z+n)**(-1/3)))
    return c


def worker(source, config):
    # Set the numerical library budget before importing NumPy/SciPy.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(source / "src"))
    from threadpoolctl import threadpool_limits
    from finite_nucleus.configuration import main
    adapter = config.parent.parent / "runtime_adapters.json"
    stats = None
    if adapter.exists():
        options = read(adapter)
        from nuclear_landscape_geometry_cache import install
        stats = install(source, Path(options["angular_cache_directory"]))
        stats["adapter_sha256"] = hashlib.sha256(Path(__file__).with_name("nuclear_landscape_geometry_cache.py").read_bytes()).hexdigest()
        stats["worker_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sys.argv = [str(source / "run.py"), str(config)]
    try:
        with threadpool_limits(limits=1):
            return main()
    finally:
        if stats is not None:
            write(Path(read(config)["output"]["directory"]) / "angular_cache.json", stats)


def run_case(case, source, output):
    started = time.monotonic()
    directory, config = Path(case["directory"]), Path(case["input"])
    if (directory / "status.json").exists():
        status = read(directory / "status.json")
        if status.get("success"):
            return dict(case=case["case"], success=True, verified_existing=True)
        return dict(case=case["case"], success=False, error="Existing failed run preserved")
    if directory.exists() and any(directory.iterdir()):
        return dict(case=case["case"], success=False, error="Existing incomplete run preserved")
    log = output / "logs" / (case["case"] + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                                  "--source-root", str(source), "--config", str(config)],
                                 cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    result = dict(case=case["case"], success=process.returncode == 0, exit_code=process.returncode,
                  elapsed_seconds=time.monotonic()-started)
    if not result["success"] and (directory / "status.json").exists():
        result["error"] = read(directory / "status.json").get("error")
    return result


def prepare(args):
    output, source = args.output.resolve(), args.source_root.resolve()
    if (output / "study.json").exists():
        if not args.resume:
            raise ValueError("Use a new output directory or explicitly resume")
        study = read(output / "study.json")
        for relative, sha in study["source_sha256"].items():
            if hashlib.sha256((source / relative).read_bytes()).hexdigest() != sha:
                raise ValueError("Pinned solver source changed: " + relative)
        for case in study["cases"]:
            if hashlib.sha256(Path(case["input"]).read_bytes()).hexdigest() != case["input_sha256"]:
                raise ValueError("A recorded input changed")
        return study
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty output")
    cases = []
    for text in args.cases:
        z, n = map(int, text.split(","))
        label = name(z, n)
        directory = output / "runs" / label
        config = output / "inputs" / (label + ".json")
        write(config, configuration(z, n, directory, shells=args.shells, kappa_max=args.kappa_max,
                                   spacing=args.spacing, radius=args.radius, b_scale=args.b_scale))
        cases.append(dict(case=label, Z=z, N=n, A=z+n, directory=str(directory), input=str(config),
                          input_sha256=hashlib.sha256(config.read_bytes()).hexdigest()))
    if len({c["case"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case")
    source_hashes = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((source / "src").rglob("*.py"))}
    study = dict(schema="pka1-even-even-landscape-v1", cases=cases, source_root=str(source),
                 source_sha256=source_hashes,
                 driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 model="PKA1 + spherical RHFB + Gogny D1S, full Dirac-Nambu empty-sea branch",
                 scope="Finite oscillator basis survey; no odd blocking, continuum, deformation or decay lifetime calculation",
                 units=dict(energy="MeV", length="fm", density="fm^-3"),
                 energy="E_with_microscopic_cm; B=-E; S2n=E(Z,N-2)-E(Z,N); S2p=E(Z-2,N)-E(Z,N)",
                 basis=dict(shells=args.shells, kappa_max=args.kappa_max, spacing=args.spacing,
                            radius=args.radius, b_scale=args.b_scale), workers=args.workers)
    write(output / "study.json", study)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shells", type=int, default=10)
    parser.add_argument("--kappa-max", type=int, default=4)
    parser.add_argument("--spacing", type=float, default=.16)
    parser.add_argument("--radius", type=float, default=24.)
    parser.add_argument("--b-scale", type=float, default=1.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.source_root.resolve(), args.config.resolve())
    if args.output is None or args.workers < 1:
        parser.error("An output and a positive worker count are required")
    study = prepare(args)
    if args.prepare_only:
        print(f"Prepared {len(study['cases'])} cases", flush=True)
        return 0
    statuses = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_case, case, args.source_root.resolve(), args.output.resolve())
                   for case in study["cases"]]
        for future in as_completed(futures):
            result = future.result()
            statuses.append(result)
            write(args.output / "batch_status.json", statuses)
            print(json.dumps({"completed": len(statuses), "total": len(futures), **result}), flush=True)
    return 0 if all(s["success"] for s in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
