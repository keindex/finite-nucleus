"""Independent finite-nucleus scalar-isovector checks on a small Dirac basis.

The tests use density variations and isospin limits rather than reference
outputs from the implementation. The forty-point grid and two oscillator
shells keep these functional checks separate from expensive SCF campaigns.
"""

from dataclasses import replace

import numpy as np
import pytest

from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.functionals.functional import SphericalFunctional
from finite_nucleus.functionals.parallel_functional import make_spherical_functional
from finite_nucleus.interactions.delta_channel import (
    ConstantDeltaExtension,
    ExponentialDeltaExtension,
)


def _problem(*, equal_species=False, proton_empty=False):
    space = DiracOscillatorBasis(
        16, shells=2, kappa_max=2, spacing=.3, radius=12.,
        parameter_set="PKO2",
    )
    random = np.random.default_rng(42819)
    normal, direction = {}, {}
    for species in (0, 1):
        for kappa, kinetic in space.kinetic.items():
            dim = len(kinetic)
            rotation, _ = np.linalg.qr(random.normal(size=(dim, dim)))
            normal[species, kappa] = (
                rotation * np.linspace(.04, .21, dim)
            ) @ rotation.T
            perturbation = random.normal(size=(dim, dim))
            direction[species, kappa] = .01 * (perturbation + perturbation.T)
    if equal_species:
        for kappa in space.kappas:
            normal[1, kappa] = normal[0, kappa].copy()
    if proton_empty:
        for kappa in space.kappas:
            normal[1, kappa] = np.zeros_like(normal[1, kappa])
    return space, normal, direction


def _delta_energy(fields):
    return fields.direct_energies["delta"] + fields.exchange_energies["delta"]


def _assert_fields_equal(left, right, *, atol=2e-10):
    for key in left.potentials:
        np.testing.assert_allclose(left.potentials[key], right.potentials[key],
                                   rtol=2e-12, atol=atol)
    np.testing.assert_allclose(left.rearrangement, right.rearrangement,
                               rtol=2e-12, atol=atol)
    np.testing.assert_allclose(left.density, right.density, rtol=2e-13, atol=2e-16)
    np.testing.assert_allclose(left.scalar_density, right.scalar_density, rtol=2e-13, atol=2e-16)
    assert left.energy_no_cm == pytest.approx(right.energy_no_cm, abs=2e-9)
    for attribute in ("direct_energies", "exchange_energies"):
        left_values, right_values = getattr(left, attribute), getattr(right, attribute)
        assert left_values.keys() == right_values.keys()
        for channel in left_values:
            assert left_values[channel] == pytest.approx(right_values[channel], abs=2e-10)


@pytest.mark.parametrize("extension", [
    ConstantDeltaExtension(coupling=5.4281),
    ExponentialDeltaExtension(coupling0=5.4, a=.3, rho0_fm3=.155),
])
def test_delta_energy_variation_includes_all_rearrangement(extension):
    space, normal, direction = _problem()
    functional = SphericalFunctional(space, backend="python", delta_extension=extension)
    baseline = SphericalFunctional(space, backend="python")
    fields, base_fields = functional.evaluate(normal), baseline.evaluate(normal)
    analytic = sum(
        2 * abs(kappa) * np.sum(
            direction[species, kappa]
            * (fields.potentials[species, kappa] - base_fields.potentials[species, kappa]).T
        )
        for species, kappa in normal
    )
    step = 1e-5
    plus = {key: value + step * direction[key] for key, value in normal.items()}
    minus = {key: value - step * direction[key] for key, value in normal.items()}
    # Only the independently identified delta interaction energy is varied;
    # the field difference removes all other channels, including kinetic terms.
    numeric = (_delta_energy(functional.evaluate(plus))
               - _delta_energy(functional.evaluate(minus))) / (2 * step)
    assert abs(analytic) > 1e-3
    assert numeric == pytest.approx(analytic, rel=2e-7, abs=2e-8)
    if isinstance(extension, ExponentialDeltaExtension):
        assert np.max(np.abs(fields.rearrangement - base_fields.rearrangement)) > 1e-4


def test_zero_delta_is_exact_baseline():
    space, normal, _ = _problem()
    baseline = SphericalFunctional(space, backend="python").evaluate(normal)
    for extension in (
        ConstantDeltaExtension(coupling=0.),
        ExponentialDeltaExtension(coupling0=0., a=.3),
    ):
        fields = SphericalFunctional(space, backend="python", delta_extension=extension).evaluate(normal)
        assert "delta" not in fields.direct_energies
        assert "delta" not in fields.exchange_energies
        assert fields.energy_no_cm == baseline.energy_no_cm
        np.testing.assert_array_equal(fields.rearrangement, baseline.rearrangement)
        for key in normal:
            np.testing.assert_array_equal(fields.potentials[key], baseline.potentials[key])


@pytest.mark.parametrize("extension", [
    ConstantDeltaExtension(coupling=5.4281),
    ExponentialDeltaExtension(coupling0=5.4, a=.3),
])
def test_equal_scalar_species_have_zero_delta_hartree_field(extension):
    space, normal, _ = _problem(equal_species=True)
    baseline = SphericalFunctional(space, mode="rh", backend="python").evaluate(normal)
    fields = SphericalFunctional(space, mode="rh", backend="python",
                                 delta_extension=extension).evaluate(normal)
    np.testing.assert_array_equal(fields.scalar_density[0], fields.scalar_density[1])
    assert fields.direct_energies["delta"] == 0.
    assert fields.exchange_energies["delta"] == 0.
    np.testing.assert_array_equal(fields.rearrangement, baseline.rearrangement)
    for key in normal:
        np.testing.assert_array_equal(fields.potentials[key], baseline.potentials[key])


def test_delta_isospin_exchange_triplet_and_unlike_species_counting():
    space, normal, _ = _problem(equal_species=True)
    coupling, delta_mass = 3.2, 980.
    # Give sigma exactly the same scalar vertex and propagator as delta.
    # For identical neutron/proton density matrices, sum_a tau_a*tau_a=3
    # predicts three times the isoscalar exchange energy, but zero Hartree.
    space.parameters = replace(
        space.parameters, m_sigma=delta_mass, g_sigma=coupling,
        a_sigma=1., b_sigma=0., c_sigma=0., d_sigma=0.,
    )
    extension = ConstantDeltaExtension(mass_mev=delta_mass, coupling=coupling)
    functional = SphericalFunctional(space, backend="python", delta_extension=extension)
    fields = functional.evaluate(normal)
    assert abs(fields.exchange_energies["sigma"]) > 1e-3
    assert fields.direct_energies["delta"] == 0.
    assert fields.exchange_energies["delta"] == pytest.approx(
        3. * fields.exchange_energies["sigma"], rel=2e-13, abs=2e-12,
    )

    # A neutron-only source gives one identical-species contraction and two
    # charge-exchange contractions for a proton probe. Subtract the Hartree
    # field so this probes isospin exchange independently of scalar sourcing.
    for kappa in space.kappas:
        normal[1, kappa] = np.zeros_like(normal[1, kappa])
    full = functional.evaluate(normal)
    base = SphericalFunctional(space, backend="python").evaluate(normal)
    direct = SphericalFunctional(space, mode="rh", backend="python",
                                 delta_extension=extension).evaluate(normal)
    base_direct = SphericalFunctional(space, mode="rh", backend="python").evaluate(normal)
    assert full.exchange_energies["delta"] == pytest.approx(
        full.exchange_energies["sigma"], rel=2e-13, abs=2e-12,
    )
    delta_fock = {
        key: full.potentials[key] - base.potentials[key]
        - direct.potentials[key] + base_direct.potentials[key]
        for key in normal
    }
    for kappa in space.kappas:
        np.testing.assert_allclose(delta_fock[1, kappa], 2. * delta_fock[0, kappa],
                                   rtol=3e-12, atol=2e-12)


@pytest.mark.parametrize("extension", [
    ConstantDeltaExtension(coupling=5.4281),
    ExponentialDeltaExtension(coupling0=5.4, a=.3),
])
def test_delta_dense_lowrank_and_parallel_fields_agree(extension):
    space, normal, _ = _problem()
    dense = SphericalFunctional(space, backend="python", fock_acceleration="dense",
                                delta_extension=extension).evaluate(normal)
    lowrank = SphericalFunctional(space, backend="python", fock_acceleration="lowrank",
                                  delta_extension=extension).evaluate(normal)
    outer = make_spherical_functional(
        space, backend="python", fock_acceleration="dense",
        delta_extension=extension, fock_outer_workers=2, threads=2,
    )
    try:
        _assert_fields_equal(dense, lowrank)
        _assert_fields_equal(dense, outer.evaluate(normal))
    finally:
        outer.close()
