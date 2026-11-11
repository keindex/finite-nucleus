"""Study identity, failure preservation and independent result checks."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_delta_comparison", ROOT / "scripts/run_delta_comparison.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def test_matching_basis_pairing_and_explicit_paper_identity(tmp_path):
    study = campaign.prepare_study(tmp_path / "study", ["O16", "Sn120"],
                                  ["RHF-NK1-DELTA", "PKA1"], "rho0")
    configs = {case["case"]: campaign.read_json(case["input"]) for case in study["cases"]}
    for nucleus in ("O16", "Sn120"):
        paper = configs["RHF-NK1-DELTA_" + nucleus]
        baseline = configs["PKA1_" + nucleus]
        for key in campaign.COMMON.keys() | {"shells", "kappa_max", "radius", "z", "n"}:
            assert paper["solver"][key] == baseline["solver"][key]
        assert paper["parameter_overrides"]["g_rho"] == 7.4242
        assert paper["solver"]["delta_extension"]["coupling"] == 5.4281
        assert "parameter_overrides" not in baseline
    identities = campaign.read_json(tmp_path / "study/models.json")
    assert identities["RHF-NK1-DELTA"]["amplitude_reference"] == "rho0"
    assert identities["RHF-NK1-DELTA"]["mass_status"]


def test_existing_outputs_are_preserved(tmp_path):
    existing = tmp_path / "important.json"
    existing.write_text("preserve", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        campaign.prepare_study(tmp_path, ["O16"], ["PKO1"], "zero")
    assert existing.read_text() == "preserve"


def test_new_study_requires_deliberate_amplitude_interpretation(tmp_path):
    with pytest.raises(SystemExit) as caught:
        campaign.main(["--output", str(tmp_path / "new"), "--dry-run"])
    assert caught.value.code != 0
    assert not (tmp_path / "new").exists()


def _completed_case(tmp_path, model="PKO1"):
    study = campaign.prepare_study(tmp_path / "study", ["O16"], [model], "zero")
    case = study["cases"][0]
    directory = Path(case["run_directory"])
    directory.mkdir()
    config = campaign.read_json(case["input"])
    config["parameter_overrides"] = config.get("parameter_overrides", {})
    campaign.write_json(directory / "resolved_config.json", config)
    campaign.write_json(directory / "status.json", {"success": True, "elapsed_seconds": 1.})
    data = {"nucleus": {"Z": 8, "N": 8, "A": 16}, "mode": "rhfb", "converged": True,
            "iterations": 20, "field_residual_mev": 1e-6, "pairing_residual_mev": 1e-7,
            "settings": {"tolerance": 1e-5}, "particle_numbers": {"n": 8., "p": 8.},
            "energy_no_cm": -120., "energy_particle_hole": -118.,
            "pairing_energies": {"n": -2., "p": 0.}, "energy_cm_microscopic": -8.,
            "energy_with_microscopic_cm": -128., "charge_rms_radius": 2.7,
            "neutron_rms_radius": 2.8, "proton_rms_radius": 2.6,
            "chemical_potentials_mev": {"n": -7., "p": -10.},
            "center_of_mass": {"is_ensemble": False},
            "diagnostics": {species: {"canonical_normalization_error": 1e-13,
                                      "idempotency_error": 1e-14,
                                      "full_fresh_hfb_commutator_mev": 1e-7}
                            for species in ("n", "p")},
            "average_pairing_gaps_mev": {"n": 1.2, "p": 0.},
            "direct_energies": {"sigma": -200.}, "exchange_energies": {"sigma": 30.},
            "canonical_levels": [{"species": species, "degeneracy": 8, "occupation": 1.}
                                 for species in ("n", "p")]}
    campaign.write_json(directory / "result.json", data)
    r = np.arange(.1, 16.1, .1)
    rho = np.exp(-r**2 / 4.)
    norm = 4 * np.pi * trapezoid(np.r_[0., r**2 * rho], x=np.r_[0., r])
    rho *= 8 / norm
    np.savetxt(directory / "profiles.csv", np.column_stack((r, rho, rho)), delimiter=",",
               header="r_fm,rho_n_fm3,rho_p_fm3", comments="")
    return study, case, data


def test_summary_energy_sign_units_and_origin_quadrature(tmp_path):
    study, case, _ = _completed_case(tmp_path)
    rows = campaign.summarize_study(tmp_path / "study")
    row = rows[0]
    assert row["success"]
    assert row["binding_energy_mev"] == 128.
    assert row["binding_per_nucleon_mev"] == 8.
    assert row["neutron_skin_fm"] == pytest.approx(.2)
    checks = campaign.read_json(tmp_path / "study/checks.json")[case["case"]]
    assert checks["density_particle_numbers"] == pytest.approx({"n": 8., "p": 8.})
    assert checks["diagnostic_thresholds"] == {
        "canonical_normalization_error": 1e-8, "idempotency_error": 1e-8,
        "full_fresh_hfb_commutator_mev": 1e-5}
    assert checks["idempotency_check_applied"]
    assert row["is_ensemble"] is False
    assert row["neutron_chemical_potential_mev"] == -7.


def test_solver_failure_keeps_identity_without_fake_numbers(tmp_path):
    study = campaign.prepare_study(tmp_path / "study", ["O16"], ["PKO1"], "zero")
    case = study["cases"][0]
    directory = Path(case["run_directory"])
    directory.mkdir()
    campaign.write_json(directory / "status.json", {"success": False, "error": "SCF did not converge"})
    rows = campaign.summarize_study(tmp_path / "study")
    assert len(rows) == 1 and rows[0]["model"] == "PKO1"
    assert not rows[0]["success"] and "SCF" in rows[0]["error"]
    assert "binding_per_nucleon_mev" not in rows[0]
    assert "FAILED" in (tmp_path / "study/REPORT.md").read_text()


@pytest.mark.parametrize("change", ["number", "energy", "converged", "identity", "nan"])
def test_bad_output_cannot_pass_checks(tmp_path, change):
    _, case, data = _completed_case(tmp_path)
    if change == "number":
        data["particle_numbers"]["n"] = 7.9
    elif change == "energy":
        data["energy_with_microscopic_cm"] = -129.
    elif change == "converged":
        data["converged"] = False
    elif change == "identity":
        data["nucleus"]["N"] = 10
    else:
        data["charge_rms_radius"] = float("nan")
    (Path(case["run_directory"]) / "result.json").write_text(json.dumps(data), encoding="utf-8")
    row, checked = campaign.summarize_case(case)
    assert not row["success"] and not checked["all_passed"]


def test_differences_preserve_refit_meaning_and_sign():
    def row(model, binding, radius, skin, gap):
        return {"model": model, "nucleus": "Ca48", "success": True,
                "binding_per_nucleon_mev": binding, "charge_radius_fm": radius,
                "neutron_skin_fm": skin, "neutron_pairing_gap_mev": gap}
    values = [row("RHF-NK1", 8., 3.5, .2, 1.),
              row("RHF-NK1-DELTA", 7.8, 3.55, .15, 1.1),
              row("PKO1", 8.2, 3.4, .25, .9)]
    differences = campaign.comparisons(values)
    refit = differences["refit_differences"][0]
    assert refit["binding_per_nucleon_mev"] == pytest.approx(-.2)
    assert refit["neutron_skin_fm"] == pytest.approx(-.05)
    assert "Refitted" in refit["definition"]
    delta_pko = next(row for row in differences["relative_to_pko_pka"] if row["model"].endswith("-DELTA"))
    assert delta_pko["binding_per_nucleon_mev"] == pytest.approx(-.4)


def test_nonfinite_result_is_recorded_as_failure_without_invalid_json(tmp_path):
    _, case, data = _completed_case(tmp_path)
    data["charge_rms_radius"] = float("nan")
    (Path(case["run_directory"]) / "result.json").write_text(json.dumps(data), encoding="utf-8")
    rows = campaign.summarize_study(tmp_path / "study")
    assert not rows[0]["success"] and "nonfinite" in rows[0]["error"]
    assert "charge_radius_fm" not in rows[0]
    assert campaign.read_json(tmp_path / "study/summary.json") == rows


def test_summarize_only_returns_failure_for_missing_runs(tmp_path):
    campaign.prepare_study(tmp_path / "study", ["O16"], ["PKO1"], "zero")
    assert campaign.main(["--output", str(tmp_path / "study"), "--summarize-only"]) == 1


def test_resume_skips_only_verified_success(tmp_path):
    _, case, _ = _completed_case(tmp_path)
    study, pending, statuses = campaign.resume_study(tmp_path / "study")
    assert not pending
    assert len(statuses) == 1 and statuses[0]["skipped_verified_success"]


@pytest.mark.parametrize("change", ["model", "reference", "input"])
def test_resume_rejects_changed_physical_experiment(tmp_path, change):
    campaign.prepare_study(tmp_path / "study", ["O16"], ["PKO1"], "zero")
    options = {}
    if change == "model":
        options["models"] = ["PKA1"]
    elif change == "reference":
        options["amplitude_reference"] = "rho0"
    else:
        path = tmp_path / "study/inputs/PKO1_O16.json"
        config = campaign.read_json(path)
        config["solver"]["pairing_strength"] = .9
        campaign.write_json(path, config)
    with pytest.raises(ValueError, match="differs|changed"):
        campaign.resume_study(tmp_path / "study", **options)


def test_resume_preserves_failed_nonempty_output_and_runs_only_missing(tmp_path):
    study = campaign.prepare_study(tmp_path / "study", ["O16"], ["PKO1", "PKA1"], "zero")
    first = Path(study["cases"][0]["run_directory"])
    first.mkdir()
    campaign.write_json(first / "status.json", {"success": False, "error": "not converged"})
    original = (first / "status.json").read_bytes()
    _, pending, statuses = campaign.resume_study(tmp_path / "study")
    assert [case["model"] for case in pending] == ["PKA1"]
    assert statuses[0]["preserved_nonempty_output"]
    assert (first / "status.json").read_bytes() == original


@pytest.mark.parametrize("diagnostic,value", [
    ("canonical_normalization_error", 1e-5),
    ("idempotency_error", 1e-3),
    ("full_fresh_hfb_commutator_mev", 1e-3),
])
def test_nonstationary_or_invalid_pure_state_is_rejected(tmp_path, diagnostic, value):
    _, case, data = _completed_case(tmp_path)
    data["diagnostics"]["n"][diagnostic] = value
    campaign.write_json(Path(case["run_directory"]) / "result.json", data)
    row, checked = campaign.summarize_case(case)
    assert not row["success"] and not checked["all_passed"]
    assert checked["diagnostic_values"]["n"][diagnostic] == value
    assert any(not checked["checks"][key] for key in (
        "canonical_normalization", "hfb_idempotency", "fresh_hfb_stationarity"))


def test_missing_diagnostic_cannot_be_silently_accepted(tmp_path):
    _, case, data = _completed_case(tmp_path)
    del data["diagnostics"]["p"]["full_fresh_hfb_commutator_mev"]
    campaign.write_json(Path(case["run_directory"]) / "result.json", data)
    row, checked = campaign.summarize_case(case)
    assert not row["success"] and not checked["all_passed"]
    assert "full_fresh_hfb_commutator_mev" in row["error"]


def test_explicit_ensemble_waives_only_pure_state_idempotency(tmp_path):
    _, case, data = _completed_case(tmp_path)
    data["center_of_mass"]["is_ensemble"] = True
    data["diagnostics"]["n"]["idempotency_error"] = .1
    campaign.write_json(Path(case["run_directory"]) / "result.json", data)
    row, checked = campaign.summarize_case(case)
    assert row["success"] and checked["all_passed"]
    assert row["is_ensemble"] is True and not checked["idempotency_check_applied"]
    assert checked["checks"]["canonical_normalization"]
    assert checked["checks"]["fresh_hfb_stationarity"]


def test_positive_chemical_potentials_are_reported_without_convergence_veto(tmp_path):
    _, case, data = _completed_case(tmp_path)
    data["chemical_potentials_mev"] = {"n": .2, "p": .1}
    campaign.write_json(Path(case["run_directory"]) / "result.json", data)
    row, checked = campaign.summarize_case(case)
    assert row["success"] and checked["all_passed"]
    assert row["neutron_chemical_potential_mev"] == .2
    assert row["proton_chemical_potential_mev"] == .1


@pytest.mark.parametrize("nucleus,binding,error,radius,radius_error", [
    ("O16", 7.9762072, .0000002, 2.6991, .0052),
    ("Ca48", 8.6666916, .0000004, 3.4771, .0020),
    ("Sn120", 8.5044880, .0000077, 4.6519, .0021),
    ("Pb208", 7.8674530, .0000055, 5.5012, .0013),
])
def test_experimental_catalog_units_and_published_values(nucleus, binding, error, radius, radius_error):
    entry = campaign.load_experimental_references()["nuclei"][nucleus]
    energy = entry["binding_per_nucleon_mev"]
    assert energy["unit"] == "MeV"
    assert energy["value"] == binding
    assert energy["uncertainty"] == error
    assert energy["value"] == pytest.approx(energy["reported_value_kev"] / 1000, abs=1e-14)
    assert energy["uncertainty"] == pytest.approx(energy["reported_uncertainty_kev"] / 1000, abs=1e-20)
    assert entry["charge_radius_fm"]["value"] == radius
    assert entry["charge_radius_fm"]["uncertainty"] == radius_error
    assert entry["charge_radius_fm"]["unit"] == "fm"


@pytest.mark.parametrize("field,value,match", [("Z", 10, "identity"), ("unit", "keV", "unit")])
def test_experimental_catalog_rejects_identity_or_unit_mismatch(tmp_path, field, value, match):
    reference = campaign.load_experimental_references()
    entry = reference["nuclei"]["O16"]
    if field == "Z":
        entry[field] = value
    else:
        entry["binding_per_nucleon_mev"][field] = value
    campaign.write_json(tmp_path / "reference.json", reference)
    with pytest.raises(ValueError, match=match):
        campaign.load_experimental_references(tmp_path / "reference.json")


def test_experimental_summary_residual_sign_and_missing_skin_roundtrip(tmp_path):
    _completed_case(tmp_path)
    theory = campaign.summarize_study(tmp_path / "study")
    directory = tmp_path / "study"
    comparisons = campaign.read_json(directory / "experiment_comparisons.json")
    row = comparisons[0]
    assert row["residual_binding_per_nucleon_mev"] == pytest.approx(8. - 7.9762072)
    assert row["residual_charge_radius_fm"] == pytest.approx(2.7 - 2.6991)
    assert row["experiment_neutron_skin_fm"] is None
    assert row["residual_neutron_skin_fm"] is None
    assert row["quoted_uncertainty_binding_per_nucleon_mev"] == .0000002
    assert row["source_binding_per_nucleon_mev"] == "AME2020"
    with (directory / "experiment_comparisons.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_row = next(csv.DictReader(stream))
    assert csv_row["residual_neutron_skin_fm"] == ""
    assert not any("pairing_gap" in field for field in row)
    snapshot = campaign.read_json(directory / "experimental_references.json")
    assert snapshot == campaign.load_experimental_references()
    report = (directory / "REPORT.md").read_text(encoding="utf-8")
    assert "7.9762072 ± 0.0000002" in report
    assert "Theory minus experiment" in report and "Not selected" in report
    assert theory == campaign.read_json(directory / "summary.json")


def test_skin_extraction_meanings_and_split_uncertainties_are_retained():
    reference = campaign.load_experimental_references()
    nuclei = reference["nuclei"]
    assert nuclei["Ca48"]["neutron_skin_fm"]["value"] == .121
    assert nuclei["Ca48"]["neutron_skin_fm"]["uncertainty"] == .026
    assert nuclei["Ca48"]["neutron_skin_fm"]["additional_model_uncertainty"] == .024
    assert nuclei["Sn120"]["neutron_skin_fm"]["model_dependent"]
    assert nuclei["Sn120"]["neutron_skin_fm"]["value"] == .148
    assert nuclei["Sn120"]["neutron_skin_fm"]["uncertainty"] == .034
    assert nuclei["Pb208"]["neutron_skin_fm"]["value"] == .283
    for chinese in (False, True):
        report = "\n".join(campaign.experimental_report_lines(reference, list(nuclei), chinese=chinese))
        assert "0.121 ± 0.026 (exp) ± 0.024 (model)" in report
        assert "PREX-I" in report and "PREX-II" in report
        assert "EDF" in report and "10.1103/PhysRevC.92.031305" in report


def test_experimental_matching_uses_nucleus_identity_not_row_position():
    reference = campaign.load_experimental_references()
    def row(nucleus):
        entry = reference["nuclei"][nucleus]
        return dict(case="PKO1_" + nucleus, model="PKO1", nucleus=nucleus,
                    Z=entry["Z"], N=entry["N"], success=True,
                    binding_per_nucleon_mev=8., charge_radius_fm=3., neutron_skin_fm=.2)
    results = campaign.experiment_comparisons([row("Pb208"), row("Ca48")], reference)
    assert [r["experiment_neutron_skin_fm"] for r in results] == [.283, .121]
    assert results[1]["additional_model_uncertainty_neutron_skin_fm"] == .024
    invalid = dict(row("O16"), N=10)
    with pytest.raises(ValueError, match="identities"):
        campaign.experiment_comparisons([invalid], reference)


@pytest.mark.parametrize("mode", ["rhf", "rhb", "hf_bcs"])
def test_report_acceptance_requires_actual_rhfb_output(tmp_path, mode):
    _, case, data = _completed_case(tmp_path)
    data["mode"] = mode
    campaign.write_json(Path(case["run_directory"]) / "result.json", data)
    row, checked = campaign.summarize_case(case)
    assert not row["success"]
    assert checked["checks"]["rhfb_mode"] is False
