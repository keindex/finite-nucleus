"""Independent energy-variation checks for the isolated omission adapter."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.functionals.functional import SphericalFunctional
from finite_nucleus.interactions.delta_channel import ConstantDeltaExtension


spec = importlib.util.spec_from_file_location("rearrangement_diagnostic",
    Path(__file__).resolve().parents[1] / "scripts/run_rearrangement_diagnostic.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def problem(parameter_set):
    space = DiracOscillatorBasis(16, shells=2, kappa_max=2, spacing=.3, radius=12., parameter_set=parameter_set)
    occupied = space.fill_hartree_fock(space.initial_potentials(), 8, 8, fractional=True)
    normal = space.normal_from_orbits(occupied)
    functional = SphericalFunctional(space, backend="python", delta_extension=ConstantDeltaExtension(coupling=5.4))
    return space, normal, functional


@pytest.mark.parametrize("parameter_set", ["PKO2", "PKA1"])
def test_omission_changes_only_projected_field(parameter_set):
    space, normal, functional = problem(parameter_set)
    original = {key: value.copy() for key, value in normal.items()}
    full = functional.evaluate(normal)
    omitted = diagnostic.OmitRearrangement(functional).evaluate(normal)
    for name in ("energy_no_cm", "kinetic_energy", "direct_energies", "exchange_energies"):
        assert getattr(omitted, name) == getattr(full, name)
    np.testing.assert_array_equal(omitted.rearrangement, full.rearrangement)
    for key in normal:
        np.testing.assert_array_equal(normal[key], original[key])
        expected = space.project_local(key[1], np.stack([full.rearrangement, full.rearrangement]))
        np.testing.assert_allclose(full.potentials[key]-omitted.potentials[key], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("parameter_set", ["PKO2", "PKA1"])
def test_variation_error_is_rearrangement_trace(parameter_set):
    space, normal, functional = problem(parameter_set)
    full = functional.evaluate(normal)
    omitted = diagnostic.OmitRearrangement(functional).evaluate(normal)
    direction = {key: value / space.mass_number for key, value in normal.items()}
    step = 1e-3
    numeric = (functional.evaluate({key: value+step*direction[key] for key, value in normal.items()}).energy_no_cm
        - functional.evaluate({key: value-step*direction[key] for key, value in normal.items()}).energy_no_cm) / (2*step)
    predicted = []
    for fields in (full, omitted):
        predicted.append(sum(2*abs(k)*np.sum(direction[t, k]*(space.kinetic[k]+fields.potentials[t, k]).T)
            for t, k in normal))
    volume = 4*np.pi*space.w*space.r**2
    mean = float(volume @ (full.density.sum(axis=0)*full.rearrangement) / space.mass_number)
    assert abs(mean) > .1
    assert numeric == pytest.approx(predicted[0], abs=3e-6)
    assert predicted[0]-predicted[1] == pytest.approx(mean, abs=2e-10)
    assert numeric-predicted[1] == pytest.approx(mean, abs=3e-6)
