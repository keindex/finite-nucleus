"""Independent limits and analytic reference solutions for PV scattering."""

import numpy as np
import pytest
from scipy.integrate import simpson

pytest.importorskip("mpmath")
import mpmath as mp

from finite_nucleus.observables.parity_violating import (
    acceptance_average, coulomb_amplitude, coulomb_jost, coulomb_s_matrix,
    current_transforms, inverse_transform, lab_to_cm, match_coulomb,
    phase_response, scattering_observables,
)


def test_coulomb_jost_matches_exact_regular_dirac_solution():
    n = np.array([1, 2, 7, 20])
    alpha_z, k, radius = .6, 2., 12.
    g, f = coulomb_jost(k, alpha_z, radius, int(n.max()))
    angles = []
    with mp.workdps(40):
        for order in n:
            gamma = mp.sqrt(int(order)**2-alpha_z**2)
            u = (mp.exp(-1j*k*radius-1j*mp.atan(alpha_z/gamma)/2)
                 *mp.hyp1f1(gamma+1j*alpha_z, 2*gamma+1, 2j*k*radius))
            angles.append(float(mp.arg(u)))
    s, unused = match_coulomb(np.array(angles), g[n-1], f[n-1], n)
    np.testing.assert_allclose(s, coulomb_s_matrix(n, alpha_z), atol=3e-14)


def test_coulomb_amplitude_reduces_to_mott_at_small_charge():
    k, az = 3., 1e-4
    angles = np.array([.08, .2, .5])
    amplitude = coulomb_amplitude(k, az, angles)
    numerical = abs(amplitude)**2/np.cos(angles/2)**2
    mott = (az/(2*k))**2*np.cos(angles/2)**2/np.sin(angles/2)**4
    np.testing.assert_allclose(numerical, mott, rtol=1e-4)


def test_gaussian_potential_born_cross_section_and_weak_interference():
    k, radius, width, strength = 2., 16., 2., -1e-4
    potential = lambda r: strength*np.exp(-(r/width)**2)
    axial = lambda r: .03*potential(r)
    angles = np.array([.12, .3, .6])
    s, response = phase_response(k, potential, axial, radius, 0., nmax=55,
                                 rtol=2e-11, max_step=.025)
    apv, cross_section = scattering_observables(k, 0., s, response, angles)
    q = 2*k*np.sin(angles/2)
    transform = np.pi**1.5*width**3*strength*np.exp(-(q*width/2)**2)
    analytic = (k/(2*np.pi))**2*np.cos(angles/2)**2*transform**2
    np.testing.assert_allclose(cross_section, analytic, rtol=8e-4)
    np.testing.assert_allclose(apv/1e9, .06, rtol=4e-4)


def test_weak_phase_response_against_independent_two_potential_difference():
    k, radius = 1.5, 12.
    potential = lambda r: -.02*np.exp(-(r/2)**2)
    axial = lambda r: -.001*np.exp(-(r/2.5)**2)
    s, response = phase_response(k, potential, axial, radius, 0., nmax=35, rtol=2e-11)
    h = .001
    plus, unused = phase_response(k, potential, axial, radius, 0., nmax=35, rtol=2e-11, weak_scale=h)
    minus, unused = phase_response(k, potential, axial, radius, 0., nmax=35, rtol=2e-11, weak_scale=-h)
    difference = (plus-minus)/(4j*h*s)
    np.testing.assert_allclose(response[:12], difference[:12].real, rtol=2e-5, atol=2e-9)


def test_current_normalization_and_gaussian_fourier_inversion():
    r, q = np.linspace(0, 20, 801), np.linspace(0, 10, 1001)
    gaussian = np.exp(-r*r/4)/(np.pi**1.5*8)
    vector = np.array([28., 20.])[:, None]*(4*np.pi*r*r*gaussian)
    tensor = np.zeros_like(vector)
    charge, weak = current_transforms(q, r, vector, tensor)
    assert charge[0] == pytest.approx(20.)
    assert weak[0] == pytest.approx(-.9890*28+.0711*20)
    density = inverse_transform(q, np.exp(-q*q), r)
    np.testing.assert_allclose(density, gaussian, atol=1e-15)
    assert 4*np.pi*simpson(r*r*density, x=r) == pytest.approx(1., abs=1e-12)


def test_lab_cm_kinematics_conserves_four_momentum_transfer():
    energy, mass = 2180., 44600.
    angle = np.deg2rad(np.array([3., 4.5, 8.]))
    k, angle_cm, jac = lab_to_cm(energy, mass, angle)
    outgoing = energy/(1+energy/mass*(1-np.cos(angle)))
    from finite_nucleus.constants import HBARC
    q2_lab = 4*energy*outgoing*np.sin(angle/2)**2
    np.testing.assert_allclose((2*k*HBARC*np.sin(angle_cm/2))**2, q2_lab, rtol=1e-12)
    assert np.all(jac > 0)


def test_acceptance_average_uses_cross_sections():
    theta = np.array([.1, .2])
    epsilon = np.ones(2)
    cross = 1/np.sin(theta)
    assert acceptance_average(theta, epsilon, cross, np.array([2., 8.])) == pytest.approx(5.)
    with pytest.raises(ValueError):
        acceptance_average(theta, epsilon*0, cross, np.array([2., 8.]))
