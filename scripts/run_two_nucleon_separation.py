#!/usr/bin/env python3
"""Calculate matched S2n/S2p from independently checked spherical RHFB energies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
from pathlib import Path
import sys

import run_delta_comparison as campaign


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "li2026-rhfb-two-nucleon-separation-v1"
DAUGHTERS = {
    "O16": {"S2n": ("O14", 8, 6), "S2p": ("C14", 6, 8)},
    "Ca48": {"S2n": ("Ca46", 20, 26), "S2p": ("Ar46", 18, 28)},
    "Sn120": {"S2n": ("Sn118", 50, 68), "S2p": ("Cd118", 48, 70)},
    "Pb208": {"S2n": ("Pb206", 82, 124), "S2p": ("Hg206", 80, 126)},
}
read_json, write_json = campaign.read_json, campaign.write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_snapshot():
    files = list((ROOT / "src").rglob("*.py"))
    files += [ROOT / "run.py", Path(__file__), ROOT / "scripts/run_delta_comparison.py"]
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(files)}


def parent_inputs(parent_output, models=None, nuclei=None):
    """Check actual parent inputs and RHFB output, not just a copied summary."""
    parent_output = Path(parent_output).resolve()
    study = read_json(parent_output / "study.json")
    models = list(study["models"] if models is None else models)
    nuclei = list(study["nuclei"] if nuclei is None else nuclei)
    if not models or set(models) - set(study["models"]):
        raise ValueError("Models must belong to the completed parent campaign")
    if not nuclei or set(nuclei) - set(DAUGHTERS) or set(nuclei) - set(study["nuclei"]):
        raise ValueError("Unsupported parent nucleus")
    result = []
    for model in models:
        for nucleus in nuclei:
            case = next(c for c in study["cases"] if (c["model"], c["nucleus"]) == (model, nucleus))
            config = read_json(case["input"])
            expected = campaign.case_configuration(model, nucleus, study["amplitude_reference"],
                                                  Path(case["run_directory"]))
            if config != expected or config["calculation"] != "rhfb":
                raise ValueError("Parent does not match the recorded RHFB experiment: " + case["case"])
            row, checks = campaign.summarize_case(case)
            if not checks["all_passed"]:
                raise ValueError("Unaccepted parent: " + case["case"])
            result.append((case, config, row))
    return study, result


def prepare_study(parent_output, output, models=None, nuclei=None):
    parent_study, parents = parent_inputs(parent_output, models, nuclei)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new empty separation output directory")
    for name in ("inputs", "runs", "logs", "case_status"):
        (output / name).mkdir()
    cases, parent_records = [], []
    for parent, config, row in parents:
        parent_result = Path(parent["run_directory"]) / "result.json"
        parent_records.append(dict(case=parent, result_sha256=digest(parent_result),
                                   input_sha256=digest(parent["input"])))
        for kind, (nucleus, z, n) in DAUGHTERS[parent["nucleus"]].items():
            name = parent["model"] + "_" + nucleus
            daughter = deepcopy(config)
            directory = output / "runs" / name
            daughter["solver"].update(z=z, n=n, checkpoint_interval=10)
            daughter["output"]["directory"] = str(directory)
            path = output / "inputs" / (name + ".json")
            write_json(path, daughter)
            cases.append(dict(case=name, model=parent["model"], nucleus=nucleus, Z=z, N=n,
                              parent_nucleus=parent["nucleus"], parent_case=parent["case"],
                              separation_kind=kind, input=str(path), run_directory=str(directory),
                              log=str(output / "logs" / (name + ".log")), input_sha256=digest(path)))
    study = dict(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
                 parent_output=str(Path(parent_output).resolve()), parents=parent_records,
                 cases=cases, models=list(dict.fromkeys(p[0]["model"] for p in parents)),
                 parent_nuclei=list(dict.fromkeys(p[0]["nucleus"] for p in parents)),
                 amplitude_reference=parent_study["amplitude_reference"],
                 method="spherical RHFB with self-consistent Gogny D1S pairing",
                 energy_definition="B=-E_with_microscopic_cm; S2q=B(parent)-B(daughter)",
                 basis_policy="Each daughter inherits its parent's shells, kappa_max, radial mesh and radius. The existing mass-dependent oscillator prescription is unchanged.",
                 numerical_change="Checkpoint every ten iterations; no change in physical or convergence settings.",
                 source_sha256=source_snapshot())
    write_json(output / "study.json", study)
    write_json(output / "models.json", read_json(Path(parent_output) / "models.json"))
    return study


def validate_study(output):
    study = read_json(Path(output) / "study.json")
    if study["schema"] != SCHEMA:
        raise ValueError("Unsupported separation study schema")
    for name, checksum in study["source_sha256"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError("Solver or campaign source changed since preparation: " + name)
    for record in study["parents"]:
        case = record["case"]
        if digest(case["input"]) != record["input_sha256"]:
            raise ValueError("Parent input changed: " + case["case"])
        if digest(Path(case["run_directory"]) / "result.json") != record["result_sha256"]:
            raise ValueError("Parent result changed: " + case["case"])
    for case in study["cases"]:
        if digest(case["input"]) != case["input_sha256"]:
            raise ValueError("Daughter input changed: " + case["case"])
    return study


def separation_row(parent, daughter, kind):
    """Use total binding energies and fail closed on species/model mismatches."""
    if kind not in ("S2n", "S2p"):
        raise ValueError("Separation kind must be S2n or S2p")
    expected = (parent["Z"], parent["N"] - 2) if kind == "S2n" else (parent["Z"] - 2, parent["N"])
    if (daughter["Z"], daughter["N"]) != expected or daughter["model"] != parent["model"]:
        raise ValueError("Incorrect daughter or interaction for two-nucleon separation")
    accepted = parent["success"] and daughter["success"]
    return dict(model=parent["model"], nucleus=parent["nucleus"], Z=parent["Z"], N=parent["N"],
                observable=kind, daughter=daughter["nucleus"], success=accepted,
                method="RHFB", parent_binding_mev=parent.get("binding_energy_mev") if accepted else None,
                daughter_binding_mev=daughter.get("binding_energy_mev") if accepted else None,
                separation_mev=parent["binding_energy_mev"] - daughter["binding_energy_mev"] if accepted else None,
                error=None if accepted else daughter.get("error") or parent.get("error"))


def summarize_study(output):
    output = Path(output).resolve()
    study = validate_study(output)
    parents = {}
    checks, daughters, rows = {}, [], []
    for record in study["parents"]:
        case = record["case"]
        row, checked = campaign.summarize_case(case)
        parents[case["case"]] = row
        checks[case["case"]] = checked
    for case in study["cases"]:
        daughter, checked = campaign.summarize_case(case)
        daughters.append(daughter)
        checks[case["case"]] = checked
        rows.append(separation_row(parents[case["parent_case"]], daughter, case["separation_kind"]))
    write_json(output / "daughter_summary.json", daughters)
    write_json(output / "checks.json", checks)
    write_json(output / "separation_energies.json", rows)
    with (output / "separation_energies.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-output", type=Path, default=ROOT / "output/li2026_delta_comparison_20261101")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--models", nargs="+", choices=campaign.MODELS)
    parser.add_argument("--nuclei", nargs="+", choices=DAUGHTERS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.summarize_only:
        rows = summarize_study(args.output)
        return 0 if all(row["success"] for row in rows) else 1
    study = (validate_study(args.output) if args.resume else
             prepare_study(args.parent_output, args.output, args.models, args.nuclei))
    if args.dry_run:
        print(f"Prepared {len(study['cases'])} RHFB daughter calculations", flush=True)
        return 0
    pending, statuses = [], []
    for case in study["cases"]:
        directory = Path(case["run_directory"])
        if directory.exists() and any(directory.iterdir()):
            row, checked = campaign.summarize_case(case)
            if not checked["all_passed"]:
                raise ValueError("Preserve nonempty failed/incomplete run; inspect before retry: " + case["case"])
            statuses.append(dict(case=case["case"], skipped_verified_success=True, exit_code=0))
        else:
            pending.append(case)
    # Start the expensive heavy nuclei first without changing any solver input.
    pending.sort(key=lambda case: -(case["Z"] + case["N"]))
    write_json(args.output / "batch_status.json", statuses)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(campaign._run_case, case, args.output) for case in pending]
        for future in as_completed(futures):
            statuses.append(future.result())
            write_json(args.output / "batch_status.json", statuses)
            accepted = sum(status.get("exit_code") == 0 for status in statuses)
            print(f"Processes completed successfully: {accepted}/{len(study['cases'])}", flush=True)
    rows = summarize_study(args.output)
    print(f"RHFB separation energies accepted: {sum(row['success'] for row in rows)}/{len(rows)}", flush=True)
    return 0 if all(row["success"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
