"""Published digits, unit conversions and provenance of the Li-2026 models."""

from dataclasses import asdict
import copy
import math

import pytest

from finite_nucleus.constants import HBARC
from finite_nucleus.config.resolution import resolve
from finite_nucleus.interactions.li2026_delta import MODEL_NAMES, build_model
from finite_nucleus.interactions.parameters import PARAMETER_SETS, get_parameters


def test_existing_named_nk1_matches_the_verified_paper_interpretation():
    expected = build_model("RHF-NK1", amplitude_reference="rho0").parameters
    assert asdict(get_parameters("RHF-NK1")) == asdict(expected)


@pytest.mark.parametrize("name,g_sigma,g_omega,g_rho,f_pi,g_delta,tensor", [
    ("RHF-NK1", 8.1814, 10.0446, 4.2595, 1.3248, 0., 1.1059),
    ("RHF-NK1-DELTA", 8.1814, 9.0387, 7.4242, .0028, 5.4281, .4467),
    ("RHF-NK2", 7.7963, 9.4614, 2.1604, 1.4321, 0., .9097),
    ("RHF-NK2-DELTA", 7.7963, 8.5418, 6.9236, .5851, 5.7828, .4831),
])
def test_printed_zero_density_couplings_and_tensor_units(
        name, g_sigma, g_omega, g_rho, f_pi, g_delta, tensor):
    model = build_model(name, amplitude_reference="zero")
    p, delta = model.parameters, model.delta
    zero = p.couplings(0.)
    assert zero["sigma"] == pytest.approx(g_sigma, rel=2e-15)
    assert zero["omega"] == pytest.approx(g_omega, rel=2e-15)
    assert zero["rho"] == g_rho
    assert zero["pi"] == f_pi
    assert p.f_rho * HBARC / (2 * p.M) == pytest.approx(tensor, rel=2e-15)
    assert delta.coupling == g_delta
    assert delta.enabled == (g_delta != 0.)
    for density in (0., p.rho0, 2 * p.rho0):
        assert delta.couplings(density) == g_delta
        assert delta.derivative(density) == 0.


def test_refits_inherit_unchanged_fields_without_extra_normalization():
    for baseline in ("RHF-NK1", "RHF-NK2"):
        p = build_model(baseline).parameters
        refit = build_model(baseline + "-DELTA").parameters
        for field in ("rho0", "M", "m_sigma", "m_omega", "m_rho", "m_pi",
                      "g_sigma", "a_sigma", "b_sigma", "c_sigma", "d_sigma",
                      "a_omega", "b_omega", "c_omega", "d_omega",
                      "a_pi", "a_rho_tensor"):
            assert getattr(p, field) == getattr(refit, field)
    assert build_model("RHF-NK1").parameters.a_sigma == .8964
    assert build_model("RHF-NK1").parameters.rho0 == .1550
    assert build_model("RHF-NK2").parameters.rho0 == .1645
    assert build_model("RHF-NK2").parameters.m_sigma == 535.0394


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_both_amplitude_interpretations_are_explicit(name):
    literal = build_model(name, amplitude_reference="zero")
    equation = build_model(name, amplitude_reference="rho0")
    table = literal.metadata["printed_table_i"]
    for channel in ("sigma", "omega"):
        assert getattr(equation.parameters, "g_" + channel) == table["g_" + channel + "_table"]
        assert getattr(literal.parameters, "g_" + channel) != getattr(equation.parameters, "g_" + channel)
        expected = table["g_" + channel + "_table"] * literal.metadata["density_factors_at_rho0"][channel]
        assert equation.parameters.couplings(equation.parameters.rho0)[channel] == pytest.approx(expected)
    assert literal.metadata["sha256"] != equation.metadata["sha256"]


def test_external_mass_assumptions_propagate_to_tensor_and_delta():
    model = build_model("RHF-NK1-DELTA", masses={"M": 939., "m_delta": 983., "m_rho": 770.})
    assert model.parameters.M == 939.
    assert model.parameters.m_rho == 770.
    assert model.delta.mass_mev == 983.
    assert model.parameters.f_rho == pytest.approx(.4467 * 2 * 939. / HBARC)
    assert model.metadata["mass_assumption_sources"]["M"] == "explicit caller assumption"
    assert model.metadata["mass_status"].startswith("M,")
    assert model.metadata["paper_saturation"]["L_mev"] == 31.935


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_standard_configuration_transports_every_numeric_field(name):
    before = copy.deepcopy(PARAMETER_SETS)
    model = build_model(name)
    config = model.to_configuration(8, 10, output_directory="output/test_li2026",
                                   solver_options={"shells": 8},
                                   output_options={"profiles": False})
    _, call, resolved = resolve(config)
    expected = asdict(model.parameters)
    expected["name"] = "PKA1"
    assert resolved["resolved_parameters"] == expected
    assert call["delta_extension"] == model.delta
    assert set(config["parameter_overrides"]) == set(expected) - {"name"}
    assert resolved["output"]["profiles"] is False
    assert PARAMETER_SETS == before
    assert get_parameters("PKA1").name == "PKA1"
    assert model.metadata["configuration_transport_label"].endswith("not the published PKA1 interaction")


def test_metadata_is_deterministic_and_json_safe():
    import json
    first = build_model("RHF-NK2-DELTA")
    second = build_model(" rhf-nk2-delta ")
    assert first == second
    assert len(first.metadata["sha256"]) == 64
    json.dumps(first.metadata, allow_nan=False)


def test_default_follows_equation_two_reference_density():
    for name in MODEL_NAMES:
        assert build_model(name) == build_model(name, amplitude_reference="rho0")


@pytest.mark.parametrize("bad", ["PKO1", "RHF-NK3", None, True])
def test_unknown_models_rejected(bad):
    with pytest.raises(ValueError, match="Unknown paper model"):
        build_model(bad)


@pytest.mark.parametrize("masses", [{"m_delta": 0.}, {"M": -1.},
                                  {"M": math.nan}, {"M": math.inf},
                                  {"M": True}, {"M": "939"},
                                  {"m_sigma": 500.}, []])
def test_invalid_or_unreported_mass_keys_rejected(masses):
    with pytest.raises(ValueError):
        build_model("RHF-NK1", masses=masses)


def test_invalid_amplitude_and_configuration_rejected():
    with pytest.raises(ValueError):
        build_model("RHF-NK1", amplitude_reference="normalized")
    model = build_model("RHF-NK1")
    for controls in ({"parameter_set": "PKO1"}, {"delta_extension": {}}, {"z": 8}):
        with pytest.raises(ValueError):
            model.to_configuration(8, 10, output_directory="out", solver_options=controls)
    for z, n in ((9, 10), (8, 1), (True, 10)):
        with pytest.raises(ValueError):
            model.to_configuration(z, n, output_directory="out")
    with pytest.raises(ValueError):
        model.to_configuration(8, 10, output_directory="out", calculation="rh")
    with pytest.raises(ValueError):
        model.to_configuration(8, 10, output_directory="out", output_options={"directory": "other"})
    for field in ("fock_scale", "isovector_fock_scale", "pion_vertex_scale", "rho_tensor_vertex_scale"):
        with pytest.raises(ValueError):
            model.to_configuration(8, 10, output_directory="out", solver_options={field: .5})
        model.to_configuration(8, 10, output_directory="out", solver_options={field: 1.})
    with pytest.raises(ValueError):
        model.to_configuration(8, 10, output_directory=None)
