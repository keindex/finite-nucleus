"""Sign, missingness and isobar tests for nuclear survey inference."""

import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("landscape", Path(__file__).resolve().parents[1] / "scripts/nuclear_landscape_analysis.py")
landscape = importlib.util.module_from_spec(spec)
spec.loader.exec_module(landscape)


def row(z, n, energy, *, accepted=True):
    return dict(case=f"Z{z}N{n}", Z=z, N=n, A=z+n, energy_mev=energy,
                accepted=accepted, lambda_n_mev=-.5, lambda_p_mev=-2.,
                neutrons_beyond_core_plus_2fm=.2, low_l_fraction_of_neutron_tail=.8)


def test_separation_sign_uses_daughter_minus_parent_total_energy():
    values = landscape.attach_separations([row(6, 6, -90), row(6, 8, -91), row(4, 8, -80)])
    assert values[1]["S2n_mev"] == 1
    assert values[1]["S2p_mev"] == 11
    assert values[1]["halo_candidate_screen"]
    assert values[1]["two_particle_emission_status"] == "closed_in_both_calculated_channels"


def test_missing_and_failed_endpoints_never_become_zero_or_crossing():
    values = landscape.attach_separations([row(8, 12, -130), row(8, 14, -135),
                                          row(8, 16, None, accepted=False), row(8, 18, -134)])
    assert values[2]["S2n_mev"] is None
    assert values[3]["S2n_mev"] is None
    crossings, limits = landscape.drip_crossings(values, kind="S2n")
    assert crossings == []
    assert limits[0]["coverage_status"] == "no_sign_change_bracketed"
    assert limits[0]["failed_or_unknown"] == ["Z8N16"]


def test_crossings_keep_reentry_and_separate_all_bound_segments():
    values = landscape.attach_separations([row(8, 10, -100), row(8, 12, -104), row(8, 14, -103),
                                          row(8, 16, -105), row(8, 18, -104)])
    crossings, limits = landscape.drip_crossings(values, kind="S2n")
    assert [c["last_positive_N"] for c in crossings] == [12, 16]
    assert limits[0]["reentries"] == [["Z8N14", "Z8N16"]]


def test_proton_crossing_axis_and_positive_lambda_are_distinct():
    values = landscape.attach_separations([row(4, 6, -50), row(6, 6, -60), row(8, 6, -59)])
    crossings, _ = landscape.drip_crossings(values, kind="S2p")
    assert crossings[0]["fixed_coordinate"] == "N"
    assert crossings[0]["last_positive_Z"] == 6
    weak = row(6, 8, -61)
    weak["lambda_n_mev"] = .1
    rows = landscape.attach_separations([row(6, 6, -60), weak])
    assert not rows[-1]["halo_candidate_screen"]


def test_isobar_mass_minimum_includes_physical_rest_mass_difference():
    # Binding alone favours smaller Z; the hydrogen/neutron difference reverses it.
    values = landscape.attach_separations([row(4, 8, -90), row(6, 6, -89.8), row(8, 4, -85)])
    minima = landscape.even_isobar_minima(values)
    assert minima[0]["Z"] == 6
    assert minima[0]["both_neighbouring_even_isobars_computed"]
    assert minima[0]["mass_rise_towards_smaller_Z_mev"] == pytest.approx(1.364694)


def test_proton_halo_screen_requires_localization_and_matching_daughter():
    parent = row(8, 6, -61)
    parent.update(lambda_p_mev=-.2, protons_beyond_neutron_core_plus_2fm=.2,
                  low_l_fraction_of_proton_tail=.8)
    values = landscape.attach_separations([row(6, 6, -60), parent])
    assert values[-1]["proton_halo_candidate_screen"]
    parent["lambda_p_mev"] = .1
    values = landscape.attach_separations([row(6, 6, -60), parent])
    assert not values[-1]["proton_halo_candidate_screen"]


def test_localization_threshold_is_reported_even_if_s2n_is_still_positive():
    parent = row(8, 18, -110)
    parent["lambda_n_mev"] = .1
    values = landscape.attach_separations([row(8, 14, -100), row(8, 16, -106), parent])
    assert values[-1]["S2n_mev"] > 0
    assert landscape.drip_crossings(values, kind="S2n")[0] == []
    crossings = landscape.localization_crossings(values)
    assert crossings[0]["first_nonnegative"] == parent["case"]


def test_unpaired_diagnostic_cannot_be_substituted_for_the_physical_survey():
    settings = dict(pairing_strength_n=1., pairing_strength_p=1., fock_scale=1.,
        isovector_fock_scale=1., pion_vertex_scale=1., rho_tensor_vertex_scale=1.,
        no_sea="full", pairing_components="long2010_radial", pairing_spin="full",
        pairing_force="Gogny D1S finite-range J=0", pairing_parameters=landscape.GOGNY_D1S,
        derivative_cusp_correction=True)
    assert landscape.survey_model_matches(settings, {})
    settings["pairing_strength_n"] = 0.
    assert not landscape.survey_model_matches(settings, {})


def test_pending_retry_cannot_hide_behind_a_completed_failed_attempt(tmp_path, monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_nuclear_landscape as report

    original, retry = tmp_path / "original", tmp_path / "retry"
    base = dict(source_root=str(tmp_path), source_sha256={}, basis={})
    case = dict(case="O28", Z=8, N=20, A=28)
    for directory, pending in ((original, False), (retry, True)):
        directory.mkdir()
        (directory / "study.json").write_text(json.dumps(base | dict(cases=[case | dict(pending=pending)])), encoding="utf-8")
    monkeypatch.setattr(report, "audit_case", lambda c, source: case | dict(
        accepted=False, energy_mev=None, error="not_completed" if c["pending"] else "failed_to_converge"))
    with pytest.raises(ValueError, match="Incomplete runs"):
        report.summarize(original, tmp_path / "report", supplements=[retry])
