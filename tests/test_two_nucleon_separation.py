"""Signed total-binding differences, species identity and RHFB input inheritance."""

import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("two_nucleon", ROOT / "scripts/run_two_nucleon_separation.py")
separation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(separation)
report_spec = importlib.util.spec_from_file_location("separation_report", ROOT / "scripts/report_two_nucleon_separation.py")
report = importlib.util.module_from_spec(report_spec)
report_spec.loader.exec_module(report)


def parent():
    return dict(model="PKO1", nucleus="O16", Z=8, N=8, success=True,
                binding_energy_mev=128., binding_per_nucleon_mev=8.)


@pytest.mark.parametrize("kind,z,n", [("S2n", 8, 6), ("S2p", 6, 8)])
def test_uses_total_binding_with_correct_sign(kind, z, n):
    daughter = dict(parent(), nucleus="daughter", Z=z, N=n,
                    binding_energy_mev=100., binding_per_nucleon_mev=100./14)
    row = separation.separation_row(parent(), daughter, kind)
    assert row["separation_mev"] == 28.
    assert row["method"] == "RHFB" and row["success"]
    assert row["parent_binding_mev"] == 128.


@pytest.mark.parametrize("kind,z,n,model", [
    ("S2n", 6, 8, "PKO1"), ("S2p", 8, 6, "PKO1"), ("S2n", 8, 6, "PKA1")])
def test_wrong_species_or_model_is_rejected(kind, z, n, model):
    daughter = dict(parent(), nucleus="daughter", Z=z, N=n, model=model)
    with pytest.raises(ValueError, match="Incorrect daughter"):
        separation.separation_row(parent(), daughter, kind)


def test_failed_daughter_does_not_supply_a_separation_energy():
    daughter = dict(model="PKO1", nucleus="O14", Z=8, N=6, success=False, error="not converged")
    row = separation.separation_row(parent(), daughter, "S2n")
    assert not row["success"]
    assert row["separation_mev"] is None
    assert row["parent_binding_mev"] is None
    assert row["error"] == "not converged"


def test_negative_separation_energy_is_not_clipped():
    daughter = dict(parent(), nucleus="O14", N=6, binding_energy_mev=130.)
    assert separation.separation_row(parent(), daughter, "S2n")["separation_mev"] == -2.


def test_daughter_plan_inherits_parent_rhfb_basis_and_pairing(tmp_path, monkeypatch):
    campaign = separation.campaign
    source = tmp_path / "parent"
    (source / "run").mkdir(parents=True)
    config = campaign.case_configuration("PKO1", "O16", "rho0", source / "run")
    campaign.write_json(source / "input.json", config)
    campaign.write_json(source / "run/result.json", {"mode": "rhfb"})
    campaign.write_json(source / "models.json", {"PKO1": {"identity": "test"}})
    case = dict(case="PKO1_O16", model="PKO1", nucleus="O16", Z=8, N=8,
                input=str(source / "input.json"), run_directory=str(source / "run"))
    monkeypatch.setattr(separation, "parent_inputs", lambda *args: (
        {"amplitude_reference": "rho0"}, [(case, config, parent())]))
    output = tmp_path / "new"
    study = separation.prepare_study(source, output)
    assert len(study["cases"]) == 2
    for daughter in study["cases"]:
        actual = campaign.read_json(daughter["input"])
        assert actual["calculation"] == "rhfb"
        for key, value in config["solver"].items():
            if key not in ("z", "n"):
                assert actual["solver"][key] == value
        assert actual["solver"]["checkpoint_interval"] == 10
        assert actual["solver"]["pairing_force"] == "gogny_d1s"
    assert [(c["Z"], c["N"]) for c in study["cases"]] == [(8, 6), (6, 8)]
    assert separation.validate_study(output) == study
    path = Path(study["cases"][0]["input"])
    invalid = campaign.read_json(path)
    invalid["calculation"] = "rhf"
    campaign.write_json(path, invalid)
    with pytest.raises(ValueError, match="input changed"):
        separation.validate_study(output)


@pytest.mark.parametrize("nucleus,s2n,s2p,s2n_error,s2p_error", [
    ("O16", 28.8874195, 22.3348376, .0000252, .0000038),
    ("Ca48", 17.2278942, 29.0315549, .0022338, .0023288),
    ("Sn120", 15.5875338, 18.9740339, .0010157, .0200217),
    ("Pb208", 14.1056489, 15.3807336, .0001085, .0204098),
])
def test_direct_ame_separation_reference_and_quoted_errors(nucleus, s2n, s2p, s2n_error, s2p_error):
    entry = report.load_references()["nuclei"][nucleus]
    assert entry["S2n"]["value"] == s2n
    assert entry["S2p"]["value"] == s2p
    assert entry["S2n"]["uncertainty"] == s2n_error
    assert entry["S2p"]["uncertainty"] == s2p_error
    for kind in ("S2n", "S2p"):
        assert entry[kind]["unit"] == "MeV"
        assert not entry[kind]["extrapolated"]


def test_experimental_residual_sign_and_failed_value_remains_null():
    reference = report.load_references()
    daughter = dict(parent(), nucleus="O14", N=6, binding_energy_mev=100.)
    good = separation.separation_row(parent(), daughter, "S2n")
    bad = separation.separation_row(parent(), dict(daughter, success=False), "S2n")
    rows = report.with_experiment([good, bad], reference)
    assert rows[0]["theory_minus_experiment_mev"] == pytest.approx(28. - 28.8874195)
    assert rows[0]["quoted_experimental_uncertainty_mev"] == .0000252
    assert rows[1]["theory_minus_experiment_mev"] is None
    assert rows[1]["separation_mev"] is None


@pytest.mark.parametrize("chinese", [True, False])
def test_reports_name_rhfb_define_total_binding_and_preserve_pending_status(chinese):
    reference = report.load_references()
    study = dict(parent_nuclei=["O16"], models=["PKO1"], parents=[{}], cases=[{}, {}])
    rows = []
    for kind, (nucleus, z, n) in separation.DAUGHTERS["O16"].items():
        daughter = dict(parent(), nucleus=nucleus, Z=z, N=n, success=False)
        rows.append(separation.separation_row(parent(), daughter, kind))
    rows = report.with_experiment(rows, reference)
    text = "\n".join(report.report_lines(study, rows, reference, chinese=chinese))
    assert "RHFB" in text and "Gogny D1S" in text
    assert "S2n(Z,N) = B(Z,N) - B(Z,N-2)" in text
    assert "S2p(Z,N) = B(Z,N) - B(Z-2,N)" in text
    assert "E_with_microscopic_cm" in text
    assert "28.8874195 ± 0.0000252" in text
    assert "未完成/未验收" in text if chinese else "Pending/unaccepted" in text
    assert "| PKO1 | O16 | 0.000000" not in text


def test_main_report_appendix_is_idempotent_and_preserves_original_text(tmp_path, monkeypatch):
    reference = report.load_references()
    study = dict(parent_nuclei=["O16"], models=["PKO1"], parents=[{}], cases=[{}, {}])
    rows = []
    for kind, (nucleus, z, n) in separation.DAUGHTERS["O16"].items():
        daughter = dict(parent(), nucleus=nucleus, Z=z, N=n, binding_energy_mev=100.)
        rows.append(separation.separation_row(parent(), daughter, kind))
    rows = report.with_experiment(rows, reference)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    directory = tmp_path / "validation/li2026_finite"
    directory.mkdir(parents=True)
    for name in ("README.md", "REPORT.md"):
        (directory / name).write_text("# Existing RHFB report\n\nOriginal theoretical results.\n", encoding="utf-8")
    report.update_main_reports(study, rows, reference)
    first = {path.name: path.read_bytes() for path in directory.iterdir()}
    report.update_main_reports(study, rows, reference)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == first
    for path in directory.iterdir():
        text = path.read_text(encoding="utf-8")
        assert "Original theoretical results." in text
        assert text.count("<!-- RHFB_TWO_NUCLEON_BEGIN -->") == 1
        assert "28.000000" in text and "Gogny D1S" in text


@pytest.mark.parametrize("change", ["nan", "negative_error", "source_record"])
def test_invalid_experimental_values_cannot_reach_reports(tmp_path, change):
    reference = report.load_references()
    entry = reference["nuclei"]["O16"]
    if change == "nan":
        entry["S2n"]["value"] = float("nan")
    elif change == "negative_error":
        entry["S2n"]["uncertainty"] = -1.
    else:
        entry["S2n"]["reported_value_kev"] = "30000.0000"
    import json
    path = tmp_path / "references.json"
    path.write_text(json.dumps(reference), encoding="utf-8")
    with pytest.raises(ValueError):
        report.load_references(path)


@pytest.fixture
def retry_report_data():
    study = dict(parent_nuclei=["O16"], models=["PKO1"], parents=[{}], cases=[{}, {}])
    rows = []
    for kind, (nucleus, z, n) in separation.DAUGHTERS["O16"].items():
        daughter = dict(parent(), nucleus=nucleus, Z=z, N=n, binding_energy_mev=100.)
        rows.append(separation.separation_row(parent(), daughter, kind))
    reference = report.load_references()
    retry = dict(original_case={"case": "PKO1_O14"}, checkpoint_iteration=10,
                 numerical_differences={"anderson": {"after": {
                     "coefficient_policy": "clip_then_restart", "nondecrease_limit": 6}}},
                 unchanged_physics_basis_pairing_and_tolerances=True,
                 selected_for_publication=True, acceptance_checks_all_passed=True)
    study["numerical_retries"] = [retry]
    return study, report.with_experiment(rows, reference), reference


@pytest.mark.parametrize("chinese", [True, False])
def test_report_discloses_numerical_retry_without_changing_method(retry_report_data, chinese):
    study, rows, reference = retry_report_data
    text = "\n".join(report.report_lines(study, rows, reference, chinese=chinese))
    assert "clip_then_restart" in text and "nondecrease_limit" in text
    assert "numerical_retries.json" in text and "PKO1_O14" in text
    assert "RHFB" in text and "Gogny D1S" in text


@pytest.mark.parametrize("field", ["unchanged_physics_basis_pairing_and_tolerances",
                                   "acceptance_checks_all_passed"])
def test_report_rejects_unverified_selected_retry(retry_report_data, field):
    study, rows, reference = retry_report_data
    study["numerical_retries"][0][field] = False
    with pytest.raises(ValueError):
        report.report_lines(study, rows, reference, chinese=True)
