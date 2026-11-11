"""Independent vertex-gradient checks; PyTorch remains an optional dependency."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vertex_comparison", ROOT / "scripts/compare_vertex_rearrangement.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.fixture(scope="module")
def functionals():
    from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
    from finite_nucleus.functionals.functional import SphericalFunctional

    torch.set_num_threads(1)
    space = DiracOscillatorBasis(16, parameter_set="PKA1", shells=4,
                                kappa_max=2, spacing=.2, radius=12.)
    original = SphericalFunctional(space, mode="rhf", backend="python")
    return space, original, driver.VertexAutogradFunctional(original)


def test_full_gradient_is_independent_of_handwritten_fields(functionals):
    space, original, alternate = functionals
    normal = space.normal_from_orbits(space.fill_hartree_fock(space.initial_potentials(), 8, 8))
    expected = original.evaluate(normal)
    with patch.object(original, "evaluate", side_effect=AssertionError("Production evaluator used")), \
         patch.object(type(space.parameters), "derivatives", side_effect=AssertionError("Manual vertex derivative used")):
        actual = alternate.evaluate(normal)
    comparison = driver.compare_fields(expected, actual)
    assert abs(comparison["energy_difference_mev"]) < 2e-9
    assert comparison["maximum_potential_difference_mev"] < 2e-9
    assert comparison["maximum_rearrangement_difference_mev"] < 2e-9
    for channel in expected.direct_energies:
        assert abs(comparison["direct_differences_mev"][channel]) < 2e-9
        assert abs(comparison["exchange_differences_mev"][channel]) < 2e-9


def test_asymmetric_variation_and_disconnected_vertex_control(functionals):
    checks = driver.fixed_density_checks(*functionals)
    assert checks["asymmetric_rotated_density"]["maximum_potential_difference_mev"] < 2e-9
    assert abs(checks["finite_difference"][-1]["error_mev"]) < 2e-5
    assert checks["detached_vertex_negative_control"]["maximum_missing_field_mev"] > .1
    assert abs(checks["detached_vertex_negative_control"]["derivative_error_vs_connected_mev"]) > .01
