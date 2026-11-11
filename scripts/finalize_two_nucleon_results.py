#!/usr/bin/env python3
"""Publish a complete separation campaign only after independent RHFB audits."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import report_two_nucleon_separation as reporting
import run_two_nucleon_separation as separation

ROOT = Path(__file__).resolve().parents[1]
read_json, write_json = separation.read_json, separation.write_json


def artifact_hashes(directory):
    hashes = {p.relative_to(directory).as_posix(): separation.digest(p)
              for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "artifact_hashes.json"}
    write_json(directory / "artifact_hashes.json", hashes)
    return hashes


def finalize(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    study = separation.validate_study(source)
    rows = reporting.archive(source, target)
    if len(rows) != len(study["cases"]) or not all(row["success"] for row in rows):
        raise ValueError("Production campaign is incomplete; partial report is preserved with status labels")
    checks = read_json(target / "checks.json")
    if not all(value["all_passed"] for value in checks.values()):
        raise ValueError("At least one endpoint failed independent RHFB acceptance")
    cases = [record["case"] for record in study["parents"]] + study["cases"]
    modes, max_ph, max_pp, positive_chemical_potentials = {}, 0., 0., []
    for case in cases:
        directory = Path(case["run_directory"])
        data = read_json(directory / "result.json")
        config = read_json(directory / "resolved_config.json")
        modes[data["mode"]] = modes.get(data["mode"], 0) + 1
        if data["mode"] != "rhfb" or config["calculation"] != "rhfb":
            raise ValueError("Non-RHFB endpoint: " + case["case"])
        controls = config["solver"]
        if controls["fock_scale"] != 1. or controls["pairing_force"] != "gogny_d1s":
            raise ValueError("Incorrect Fock or pairing prescription: " + case["case"])
        if controls["pairing_strength"] != 1. or controls["no_sea"] != "full":
            raise ValueError("Changed pairing strength or no-sea convention")
        max_ph = max(max_ph, data["field_residual_mev"])
        max_pp = max(max_pp, data["pairing_residual_mev"])
        if any(value > 0 for value in data["chemical_potentials_mev"].values()):
            positive_chemical_potentials.append(dict(case=case["case"],
                chemical_potentials_mev=data["chemical_potentials_mev"]))
    max_difference_error = max(abs(row["separation_mev"] -
                                   (row["parent_binding_mev"] - row["daughter_binding_mev"])) for row in rows)
    if max_difference_error > 1e-12:
        raise ValueError("Published separation energies differ from total-binding differences")
    parents = {record["case"]["case"]: record["case"] for record in study["parents"]}
    for case in study["cases"]:
        before = read_json(parents[case["parent_case"]]["input"])
        after = read_json(case["input"])
        for key, value in before["solver"].items():
            if key not in ("z", "n", "restart_file", "max_iterations", "anderson") and after["solver"][key] != value:
                raise ValueError("Unmatched parent/daughter control: " + key)
        if before.get("parameter_overrides", {}) != after.get("parameter_overrides", {}):
            raise ValueError("Parent and daughter interactions differ")
    main = ROOT / "validation/li2026_finite"
    theory_names = ("summary.json", "summary.csv", "checks.json", "comparisons.json")
    theory_hashes = {name: separation.digest(main / name) for name in theory_names}
    baseline = ROOT / ".scratch/experiment_theory_before.json"
    if baseline.is_file() and theory_hashes != read_json(baseline):
        raise ValueError("Original parent theory tables changed")
    # Refresh the final source inventory without claiming a retrospective clean checkout.
    snapshot_path = main / "source_manifest.json"
    snapshot = read_json(snapshot_path)
    inventory = set(snapshot["files"])
    inventory.update(p.relative_to(ROOT).as_posix() for folder in ("scripts", "tests", "src")
                     for p in (ROOT / folder).rglob("*.py"))
    inventory.update(("references/two_nucleon_experiment.json", "references/finite_nucleus_experiment.json"))
    snapshot["created_utc"] = datetime.now(timezone.utc).isoformat()
    snapshot["files"] = {name: separation.digest(ROOT / name) for name in sorted(inventory)}
    update = "Matched RHFB S2n/S2p extension: reuse checked parent energies, calculate daughters, compare to direct AME2020 linear combinations."
    if update not in snapshot["campaign_updates"]:
        snapshot["campaign_updates"].append(update)
    write_json(snapshot_path, snapshot)
    write_json(Path(study["parent_output"]) / "source_manifest.json", snapshot)
    verification_path = target / "verification.json"
    verification = read_json(verification_path)
    verification.update(production_complete=True, cases_accepted=len(rows), endpoints_accepted=len(cases),
                        actual_raw_modes=modes, max_ph_residual_mev=max_ph,
                        max_pp_residual_mev=max_pp, max_total_binding_difference_error_mev=max_difference_error,
                        parent_theory_files_unchanged_sha256=theory_hashes,
                        parent_daughter_controls_and_interactions_matched=True,
                        parent_and_daughter_raw_results_rechecked=True,
                        positive_chemical_potential_endpoints=positive_chemical_potentials,
                        numerical_retries=study.get("numerical_retries", []),
                        completed_utc=datetime.now(timezone.utc).isoformat())
    verification["scope"] = "Software tests and completed independent RHFB endpoint acceptance. No deformation search, basis extrapolation or global-ground-state certification is claimed."
    verification["postprocessing_source_sha256"] = {p.relative_to(ROOT).as_posix(): separation.digest(p)
        for p in (Path(__file__), ROOT / "scripts/report_two_nucleon_separation.py",
                  ROOT / "references/two_nucleon_experiment.json", ROOT / "tests/test_two_nucleon_separation.py")}
    write_json(verification_path, verification)
    main_verification = read_json(main / "verification.json")
    main_verification["two_nucleon_extension"] = dict(
        report="../li2026_separation/README.md", production_complete=True,
        separation_energies_accepted=len(rows), raw_endpoint_modes=modes,
        method="spherical RHFB with self-consistent Gogny D1S pairing",
        numerical_retry_count=len(study.get("numerical_retries", [])),
        original_parent_theory_files_unchanged=True)
    write_json(main / "verification.json", main_verification)
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
    task_prose = [p for folder in (main, target) for p in folder.glob("*.md")]
    task_prose += [ROOT / name for name in ("scripts/run_two_nucleon_separation.py",
        "scripts/report_two_nucleon_separation.py", "scripts/finalize_two_nucleon_results.py",
        "tests/test_two_nucleon_separation.py", "docs/DELTA_COMPARISON.md")]
    if any("\u2014" in path.read_text(encoding="utf-8") for path in task_prose):
        raise ValueError("Forbidden em dash in task prose")
    artifact_hashes(main)
    artifact_hashes(target)
    manifest = ROOT / "MANIFEST.sha256"
    paths = {line.split("  ", 1)[1] for line in manifest.read_text(encoding="utf-8").splitlines() if line}
    paths.update(p.relative_to(ROOT).as_posix() for p in target.rglob("*") if p.is_file())
    paths.update(("scripts/run_two_nucleon_separation.py", "scripts/report_two_nucleon_separation.py",
                  "scripts/finalize_two_nucleon_results.py", "tests/test_two_nucleon_separation.py",
                  "references/two_nucleon_experiment.json"))
    if any(name.startswith("references/2608.13902v1.pdf-") for name in paths):
        raise ValueError("Do not incorporate the user's untracked original paper directory")
    manifest.write_text("".join(f"{separation.digest(ROOT / name)}  {name}\n" for name in sorted(paths)), encoding="utf-8")
    for directory in (main, target):
        if any(separation.digest(directory / name) != checksum
               for name, checksum in read_json(directory / "artifact_hashes.json").items()):
            raise ValueError("Artifact hash verification failed")
    if any(separation.digest(ROOT / name) != checksum for checksum, name in
           (line.split("  ", 1) for line in manifest.read_text(encoding="utf-8").splitlines())):
        raise ValueError("Repository manifest verification failed")
    result = dict(complete=True, accepted=len(rows), endpoint_modes=modes,
                  manifest_entries_verified=len(paths), report=str(target / "README.md"))
    write_json(source / "completion.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "output/li2026_two_nucleon_20261101")
    parser.add_argument("--output", type=Path, default=ROOT / "validation/li2026_separation")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args(argv)
    if args.wait:
        study = read_json(args.source / "study.json")
        while True:
            status_paths = [args.source / "case_status" / (case["case"] + ".json") for case in study["cases"]]
            if all(path.is_file() for path in status_paths):
                # The driver writes its final list after consuming the last future.
                try:
                    batch = read_json(args.source / "batch_status.json")
                    if len(batch) == len(study["cases"]):
                        break
                except (OSError, ValueError):
                    pass
            time.sleep(45)
    print(json.dumps(finalize(args.source, args.output), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
