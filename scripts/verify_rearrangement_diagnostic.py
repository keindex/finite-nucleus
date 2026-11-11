#!/usr/bin/env python3
"""Independently audit saved rearrangement tables, integrals and deliverables."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "validation/rhfb_rearrangement"
STUDY = ROOT / "output/rhfb_rearrangement_20261102"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    summary = read(REPORT / "summary.json")
    full_rows, omissions = summary["fixed_density"], summary["selfconsistent_omissions"]
    assert len(full_rows) == 32 and len(omissions) == 4
    comparisons = []
    for row in full_rows:
        assert row["method"] == "RHFB"
        case = row["model"] + "_" + row["nucleus"]
        directory = STUDY / "cases" / case
        table = np.loadtxt(directory / "fixed_density_fields.csv", delimiter=",", skiprows=1)
        radius, neutron, proton, rearrangement = table.T
        with np.load(directory / "fixed_density_fields.npz") as state:
            np.testing.assert_array_equal(radius, state["r_fm"])
            mean = float(np.sum(4*np.pi*state["w_fm"]*radius**2*(neutron+proton)*rearrangement) / row["A"])
        assert abs(mean-row["sigma_r_density_weighted_mean_mev"]) < 1e-10
        for filename, checksum in row["baseline_sha256"].items():
            assert digest(ROOT / row["source_run"] / filename) == checksum
    for omission in omissions:
        nucleus = omission["nucleus"]
        full = read(ROOT / "output/li2026_delta_comparison_20261101/runs" / f"RHF-NK1-DELTA_{nucleus}" / "result.json")
        path = STUDY / "cases" / f"RHF-NK1-DELTA_{nucleus}" / "without_rearrangement"
        omitted = read(path / "result.json")
        assert full["mode"] == omitted["mode"] == "rhfb"
        assert omitted["settings"]["rearrangement_in_single_particle_field"] is False
        assert "nonvariational" in omitted["validation_status"].lower()
        actual_binding_change = full["energy_with_microscopic_cm"]-omitted["energy_with_microscopic_cm"]
        assert abs(actual_binding_change-omission["difference_without_minus_full"]["binding_mev"]) < 1e-10
        assert abs(actual_binding_change / full["nucleus"]["A"]-omission["difference_without_minus_full"]["binding_per_nucleon_mev"]) < 1e-10
        for data in (full, omitted):
            assert abs(data["energy_no_cm"]-data["energy_particle_hole"]-sum(data["pairing_energies"].values())) < 1e-8
            assert abs(data["energy_with_microscopic_cm"]-data["energy_no_cm"]-data["energy_cm_microscopic"]) < 1e-8
        for key, raw_name in (("charge_radius_fm", "charge_rms_radius"), ("neutron_radius_fm", "neutron_rms_radius"), ("proton_radius_fm", "proton_rms_radius")):
            assert abs(omitted[raw_name]-full[raw_name]-omission["difference_without_minus_full"][key]) < 1e-12
        original_residual = max(omission["original_functional_hfb_commutator_at_omitted_endpoint_mev"].values())
        diagnostic_residual = max(omission["omitted_functional_hfb_commutator_at_omitted_endpoint_mev"].values())
        assert diagnostic_residual < 1e-5 and original_residual > 100*max(diagnostic_residual, 1e-5)
        comparisons.append({"nucleus": nucleus, "delta_binding_mev": actual_binding_change,
            "original_functional_commutator_mev": original_residual, "diagnostic_commutator_mev": diagnostic_residual})
    experiment = read(ROOT / "references/finite_nucleus_experiment.json")
    with (REPORT / "experimental_comparisons.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    for row in rows:
        ref = experiment["nuclei"][row["nucleus"]][row["observable"]]
        assert float(row["experiment"]) == ref["value"]
        assert float(row["experiment_quoted_uncertainty"]) == ref["uncertainty"]
        assert abs(float(row["full"])-float(row["experiment"])-float(row["full_minus_experiment"])) < 1e-12
    provenance = read(REPORT / "provenance.json")
    for section in ("sources_sha256", "solver_sources_sha256"):
        for name, checksum in provenance[section].items():
            assert digest(ROOT / name) == checksum, name
    figure_metadata = read(REPORT / "figure_metadata.json")
    assert len(figure_metadata) == 15
    for figure in figure_metadata:
        assert digest(ROOT / figure["path"]) == figure["sha256"]
    verification = read(REPORT / "verification.json")
    verification["independent_saved_data_audit_passed"] = True
    verification["independent_stationarity_comparisons"] = comparisons
    (REPORT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"fixed_density_cases": len(full_rows), "omission_cases": len(omissions),
        "experimental_rows": len(rows), "figure_files": len(figure_metadata), "passed": True}, indent=2))


if __name__ == "__main__":
    main()
