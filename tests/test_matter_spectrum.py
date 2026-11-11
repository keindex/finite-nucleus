"""Independent angular limits and on-shell consistency of matter spectra."""

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.delta_channel import ConstantDeltaExtension
from finite_nucleus.numerics.kernels import channel_kernel, rho_tensor_kernel, rho_vt_kernel
from finite_nucleus.solvers.matter import solve_matter_spectrum
from test_matter_delta_tensor import _angular_trace_kernels


@pytest.mark.parametrize("channel", ["sigma", "omega", "rho", "pi", "delta"])
def test_regular_kernels_at_zero_and_finite_momentum_against_angular_integration(channel):
    nodes, weights = leggauss(100)
    q, mass, g = .91, 2.7, 3.2
    for p in (0., 1e-10, 1e-4, .8, 4.):
        propagator = 1 / (mass**2 + p*p + q*q - 2*p*q*nodes)
        t = 2*q * (weights @ propagator)
        f = q * (weights @ (nodes*propagator))
        if channel in ("sigma", "delta"):
            expected = g*g * np.array([t, t, -2*f])
        elif channel in ("omega", "rho"):
            expected = g*g * np.array([2*t, -4*t, -4*f])
        else:
            expected = g*g * np.array([-t, -t, 2/mass**2*((p*p+q*q)*f-p*q*t)])
        actual = [a[0, 0] for a in channel_kernel(channel, [p], [q], mass, g)]
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=2e-13)


@pytest.mark.parametrize("contact", ["retain", "subtract"])
def test_tensor_kernels_at_zero_momentum_against_dirac_source_traces(contact):
    mass, vector, tensor, q = 3.9, 2.4, .8, .9
    for p in (0., 1e-9):
        reference = _angular_trace_kernels(p, q, mass, contact)
        tt = [a[0, 0] for a in rho_tensor_kernel([p], [q], mass, tensor, contact=contact)]
        vt = [a[0, 0] for a in rho_vt_kernel([p], [q], mass, vector, tensor)]
        np.testing.assert_allclose(tt, tensor*tensor*reference[:3], rtol=1e-10, atol=2e-13)
        np.testing.assert_allclose(vt, vector*tensor*reference[3:], rtol=1e-10, atol=2e-13)


@pytest.mark.parametrize("alpha", [0., .5, 1.])
def test_spectrum_matches_fermi_chemical_potentials_and_has_continuous_zero_limit(alpha):
    density = .16
    kf = [np.cbrt(3*np.pi**2*density*f) for f in ((1+alpha)/2, (1-alpha)/2) if f > 0]
    momenta = np.array([0., 1e-8, *kf, 4.])
    spectrum = solve_matter_spectrum(momenta, density, alpha, "PKA1", points=24,
                                     delta_extension=ConstantDeltaExtension(coupling=5.4))
    for species, fields in spectrum.self_energies.items():
        i = int(np.flatnonzero(momenta == spectrum.fermi_momenta[species])[0])
        assert abs(spectrum.single_particle_energies[species][i]
                   - spectrum.matter.chemical_potentials[species]) < 1e-10
        assert abs(fields["V"][0]) < 1e-14
        assert abs(fields["S"][0] - fields["S"][1]) < 1e-9
        assert abs(fields["0"][0] - fields["0"][1]) < 1e-9
        assert abs(fields["S"][0]) > 100
        for component in ("S", "0", "V"):
            np.testing.assert_allclose(fields[component][i],
                                       spectrum.matter.fermi_self_energies[species][component], atol=1e-11)
            summed = sum(values[component] for group in spectrum.channel_self_energies[species].values()
                         for values in group.values())
            np.testing.assert_allclose(fields[component], summed, atol=1e-11)


def test_hartree_spectrum_has_constant_fields_and_free_effective_mass_dispersion():
    momenta = np.array([0., .3, 1.5, 4.])
    spectrum = solve_matter_spectrum(momenta, mode="rh", parameter_set="PKO2", points=24)
    fields = spectrum.self_energies["n"]
    np.testing.assert_allclose(fields["S"], fields["S"][0], atol=1e-13)
    np.testing.assert_allclose(fields["0"], fields["0"][0], atol=1e-13)
    np.testing.assert_allclose(fields["V"], 0., atol=1e-14)
    expected = np.sqrt((momenta*HBARC)**2 + (938.9+fields["S"])**2) + fields["0"]
    np.testing.assert_allclose(spectrum.single_particle_energies["n"], expected, atol=1e-11)


@pytest.mark.parametrize("momenta", [[], [-1.], [np.nan], [np.inf], [[0.]], .5])
def test_invalid_spectrum_momenta_are_rejected(momenta):
    with pytest.raises(ValueError, match="momenta"):
        solve_matter_spectrum(momenta)
