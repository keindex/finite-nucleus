"""Independent normalization, angular projection and HFB variational checks."""

import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from finite_nucleus.pairing.pairing import D1S, GognyParameters, GognyD1SPairing, singlet_radial_kernel, triplet_radial_kernel, j0_radial_kernel
from finite_nucleus.basis.radial import ho_radial
from finite_nucleus.basis.spherical_angular import orbital_l, spinor_spherical_harmonic


def radial_basis(kappas, dimension=2, count=150, b=1.8):
    x, weights = leggauss(count)
    r, weights = (x + 1.0) * 7.0, weights * 7.0
    basis = {k: np.column_stack([ho_radial(n, orbital_l(k), r, b)[0]
                                for n in range(dimension)]) for k in kappas}
    return r, weights, basis


class PairingTests(unittest.TestCase):
    def test_singlet_pair_angular_projection_from_explicit_spinors(self):
        # No Legendre machinery from pairing.py is used in this check.
        theta1, phi1, theta2, phi2 = 0.71, 0.39, 1.17, 2.06
        z = (np.cos(theta1) * np.cos(theta2)
             + np.sin(theta1) * np.sin(theta2) * np.cos(phi1 - phi2))
        time_reversal = np.array([[0, -1], [1, 0]])
        singlet = np.array([[0, 1], [-1, 0]]) / np.sqrt(2.0)
        for kappa in (-1, 1, -2, 2, -3, 3, -4):
            q = np.zeros((2, 2), complex)
            twice_j = 2 * abs(kappa) - 1
            for twice_m in range(-twice_j, twice_j + 1, 2):
                a = spinor_spherical_harmonic(kappa, twice_m, theta1, phi1)
                b = time_reversal @ spinor_spherical_harmonic(
                    kappa, twice_m, theta2, phi2).conj()
                q += np.outer(a, b)
            actual = np.sum(singlet * q)
            expected = (2 * abs(kappa) / (4 * np.pi * np.sqrt(2.0))
                        * eval_legendre(orbital_l(kappa), z))
            self.assertAlmostEqual(actual.real, expected, delta=2e-15)
            self.assertLess(abs(actual.imag), 2e-15)

    def test_analytic_angular_kernel_against_direct_gauss_quadrature(self):
        r = np.array([0.0, 0.013, 0.3, 1.8, 5.0, 15.0, 30.0])
        z, w = leggauss(600)
        separation2 = ((r[:, None, None] - r[None, :, None]) ** 2
                       + 2 * r[:, None, None] * r[None, :, None] * (1 - z))
        potential = sum(c * np.exp(-separation2 / mu**2)
                        for c, mu in zip(D1S.singlet_strengths, D1S.mu))
        for la, lb in ((0, 0), (1, 1), (2, 5), (8, 8)):
            expected = np.einsum("ijk,k->ij", potential,
                                 w * eval_legendre(la, z) * eval_legendre(lb, z))
            actual = singlet_radial_kernel(r, la, lb)
            np.testing.assert_allclose(actual, expected, atol=4e-10, rtol=2e-9)
        np.testing.assert_allclose(D1S.singlet_strengths, [190.83, -119.624], atol=3e-13)

    def test_two_particle_0s_gaussian_matrix_element_and_gap_factor(self):
        # An independently integrated relative-coordinate Gaussian gives this
        # closed-form antisymmetrized 0s^2 singlet matrix element.  It detects
        # missing/excess factors 2, j degeneracy, 4pi and radial powers.
        for b in (1.3, 2.1):
            r, w, basis = radial_basis([-1], dimension=1, b=b)
            interaction = GognyD1SPairing(r, w, basis, component_mode="upper")
            pair_element = sum(c * (mu**2 / (mu**2 + 2 * b**2)) ** 1.5
                               for c, mu in zip(D1S.singlet_strengths, D1S.mu))
            anomalous = {-1: np.array([[0.37]])}
            delta = interaction.apply(anomalous)
            self.assertAlmostEqual(delta[-1][0, 0], -0.37 * pair_element, delta=3e-12)
            self.assertAlmostEqual(interaction.energy(anomalous),
                                   0.37**2 * pair_element, delta=3e-12)
            self.assertGreater(delta[-1][0, 0], 0.0)

    def test_spin_orbit_partner_degeneracy_in_constant_potential_limit(self):
        # Integral P_l P_l'=2 delta_ll'/(2l+1), so a filled partner gives
        # Delta_a=-d_b V kappa_b/[2(2l+1)] for identical radial wavefunctions.
        parameters = GognyParameters((1e8,), (-7.0,), (0.0,), (0.0,), (0.0,))
        r, w, basis = radial_basis([1, -2, -1], dimension=1)
        interaction = GognyD1SPairing(r, w, basis, parameters=parameters, spin_channel="singlet", component_mode="upper")
        anomalous = {1: np.array([[0.0]]), -2: np.array([[0.3]]), -1: np.array([[0.0]])}
        delta = interaction.apply(anomalous)
        self.assertAlmostEqual(delta[1][0, 0], 4 * 7.0 * 0.3 / 6, delta=1e-12)
        self.assertAlmostEqual(delta[-2][0, 0], delta[1][0, 0], delta=1e-12)
        self.assertAlmostEqual(delta[-1][0, 0], 0.0, delta=1e-12)

    def test_full_offdiagonal_density_energy_variation_and_linearity(self):
        r, w, basis = radial_basis([-1, 1, -2], dimension=3)
        interaction = GognyD1SPairing(r, w, basis, component_mode="upper")
        rng = np.random.default_rng(28107)
        anomalous, direction = {}, {}
        for k in basis:
            a, q = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
            anomalous[k], direction[k] = (a + a.T) * 0.08, (q + q.T) * 0.1
        delta = interaction.apply(anomalous)
        self.assertGreater(np.linalg.norm(delta[-1] - np.diag(np.diag(delta[-1]))), 0.01)
        epsilon = 1e-5
        actual = (interaction.energy({k: anomalous[k] + epsilon * direction[k] for k in basis})
                  - interaction.energy({k: anomalous[k] - epsilon * direction[k] for k in basis})) / (2 * epsilon)
        expected = -sum(2 * abs(k) * np.sum(delta[k] * direction[k]) for k in basis)
        self.assertAlmostEqual(actual, expected, delta=5e-10)
        opposite = interaction.apply({k: -a for k, a in anomalous.items()})
        for k in basis:
            np.testing.assert_allclose(opposite[k], -delta[k], atol=1e-14)
            np.testing.assert_allclose(delta[k], delta[k].T, atol=1e-14)

    def test_arbitrary_basis_rotation_covariance(self):
        r, w, basis = radial_basis([-1, -2], dimension=3)
        rng = np.random.default_rng(511)
        rotation = {k: np.linalg.qr(rng.normal(size=(3, 3)))[0] for k in basis}
        anomalous = {k: np.diag([0.15, 0.4, -0.1]) for k in basis}
        rotated_basis = {k: u @ rotation[k] for k, u in basis.items()}
        rotated_anomalous = {k: rotation[k].T @ a @ rotation[k] for k, a in anomalous.items()}
        original = GognyD1SPairing(r, w, basis, component_mode="upper")
        rotated = GognyD1SPairing(r, w, rotated_basis, component_mode="upper")
        delta, rotated_delta = original.apply(anomalous), rotated.apply(rotated_anomalous)
        for k in basis:
            np.testing.assert_allclose(rotated_delta[k], rotation[k].T @ delta[k] @ rotation[k], atol=2e-14)
        self.assertAlmostEqual(original.energy(anomalous), rotated.energy(rotated_anomalous), delta=2e-14)

    def test_dirac_component_vertices_and_vanishing_mixed_pair_block(self):
        r, w, basis = radial_basis([-1, 1], dimension=2)
        upper = {-1: np.column_stack((basis[-1], np.zeros_like(basis[-1])))}
        lower = {-1: np.column_stack((np.zeros_like(basis[1]), basis[1]))}
        anomalous = {-1: np.array([[.3, .1, .2, .1], [.1, .2, .1, .3],
                                  [.2, .1, .1, .02], [.1, .3, .02, .05]])}
        full = GognyD1SPairing(r, w, upper, basis_lower=lower, component_mode="dirac_singlet", spin_channel="singlet")
        delta = full.apply(anomalous)[-1]
        np.testing.assert_array_equal(delta[:2, 2:], np.zeros((2, 2)))
        self.assertGreater(np.linalg.norm(delta[2:, 2:]), 0.01)
        # GG and FF vertices can exchange a pair: lower-only anomalous
        # density induces a nonzero upper Delta (the force is finite range).
        lower_only = np.zeros((4, 4))
        lower_only[2:, 2:] = anomalous[-1][2:, 2:]
        self.assertGreater(np.linalg.norm(full.apply({-1: lower_only})[-1][:2, :2]), 0.001)
        mixed_only = np.zeros((4, 4))
        mixed_only[:2, 2:], mixed_only[2:, :2] = .2, .2
        np.testing.assert_array_equal(full.apply({-1: mixed_only})[-1], np.zeros((4, 4)))
        upper_only = GognyD1SPairing(r, w, upper, component_mode="upper")
        np.testing.assert_array_equal(upper_only.apply(anomalous)[-1][2:, :], np.zeros((2, 4)))
        # The two-component extension must obey the same variational identity.
        q = np.diag([.2, -.1, .05, .12])
        eps = 1e-5
        numerical = (full.energy({-1: anomalous[-1] + eps*q})
                     - full.energy({-1: anomalous[-1] - eps*q})) / (2*eps)
        self.assertAlmostEqual(numerical, -2*np.sum(delta*q), delta=1e-10)

    def test_uniform_radial_grid_converges_to_gaussian_result(self):
        b, previous = 1.7, None
        exact = sum(c * (mu**2 / (mu**2 + 2*b**2))**1.5
                    for c, mu in zip(D1S.singlet_strengths, D1S.mu))
        for h in (.2, .1, .05):
            r = np.arange(1, round(14/h)+1)*h
            w = np.full(len(r), h)
            w[-1] *= .5
            basis = {-1: ho_radial(0, 0, r, b)[0][:, None]}
            actual = -GognyD1SPairing(r, w, basis, component_mode="upper").apply({-1: np.ones((1, 1))})[-1][0, 0]
            self.assertAlmostEqual(actual, exact, delta=2e-11)
            if previous is not None:
                self.assertAlmostEqual(actual, previous, delta=2e-11)
            previous = actual

    def test_complete_spin_exchange_from_explicit_jm_pair_wavefunction(self):
        # Independent spin-summed matrix element of (W-H)+(B-M)P_sigma.
        # This checks the relative sign of both j=l+/-1/2 partners and the
        # normalization of the triplet derivative term, not just its energy.
        theta1, phi1, theta2, phi2 = .67, .31, 1.37, 2.41
        z = (np.cos(theta1)*np.cos(theta2)
             + np.sin(theta1)*np.sin(theta2)*np.cos(phi1-phi2))
        reversal = np.array([[0., -1.], [1., 0.]])
        def pair(kappa, theta_a, phi_a, theta_b, phi_b):
            q = np.zeros((2, 2), complex)
            twice_j = 2*abs(kappa)-1
            for m in range(-twice_j, twice_j+1, 2):
                a = spinor_spherical_harmonic(kappa, m, theta_a, phi_a)
                b = reversal @ spinor_spherical_harmonic(kappa, m, theta_b, phi_b).conj()
                q += np.outer(a, b)
            return q
        def derivative(ell):
            return (0. if ell == 0 else ell*(z*eval_legendre(ell, z)
                                             - eval_legendre(ell-1, z))/(z*z-1))
        for ka, kb in ((-1, -1), (1, -2), (-2, 2), (3, -4), (-3, -3)):
            qa, qb = pair(ka, theta1, phi1, theta2, phi2), pair(kb, theta1, phi1, theta2, phi2)
            np.testing.assert_allclose(qa, -pair(ka, theta2, phi2, theta1, phi1).T, atol=2e-15)
            la, lb = orbital_l(ka), orbital_l(kb)
            for wi, bi, hi, mi in zip(D1S.W, D1S.B, D1S.H, D1S.M):
                direct = (wi-hi)*np.vdot(qa, qb)+(bi-mi)*np.vdot(qa, qb.T)
                singlet = ((wi-bi-hi+mi)*4*abs(ka*kb)/(32*np.pi**2)
                           * eval_legendre(la, z)*eval_legendre(lb, z))
                triplet = ((wi+bi-hi-mi)*np.sign(ka*kb)/(8*np.pi**2)
                           * (1-z*z)*derivative(la)*derivative(lb))
                self.assertAlmostEqual(direct.real, singlet+triplet, delta=2e-13)
                self.assertLess(abs(direct.imag), 2e-13)
        np.testing.assert_allclose(D1S.triplet_strengths, [-4.37, 1.278], atol=3e-13)

    def test_triplet_analytic_kernel_matches_direct_angle_quadrature(self):
        r = np.array([0., .03, .4, 2., 7., 20.])
        z, w = leggauss(500)
        def derivative(ell):
            return (np.zeros_like(z) if ell == 0 else
                    ell*(z*eval_legendre(ell,z)-eval_legendre(ell-1,z))/(z*z-1))
        s2 = ((r[:,None,None]-r[None,:,None])**2
              +2*r[:,None,None]*r[None,:,None]*(1-z))
        potential = sum(c*np.exp(-s2/mu**2) for c,mu in zip(D1S.triplet_strengths,D1S.mu))
        for la,lb in ((0,3),(1,1),(2,5),(8,8)):
            expected=np.einsum("ijk,k->ij",potential,w*(1-z*z)*derivative(la)*derivative(lb))
            np.testing.assert_allclose(triplet_radial_kernel(r,la,lb),expected,atol=3e-11,rtol=1e-8)

    def test_spin_independent_constant_force_cancels_partner_pair_scattering(self):
        # For a constant spin-independent V, the normalized J=0 pair states
        # of different j are orthogonal.  S=0 alone incorrectly couples the
        # spin-orbit partners; adding S=1 must cancel it exactly.
        parameters=GognyParameters((1e8,),(-7.,),(0.,),(0.,),(0.,))
        r,w,basis=radial_basis([1,-2,2,-3],dimension=1)
        interaction=GognyD1SPairing(r,w,basis,parameters=parameters,component_mode="upper")
        anomalous={k:np.array([[.3 if k==-2 else 0.]]) for k in basis}
        delta=interaction.apply(anomalous)
        self.assertAlmostEqual(delta[-2][0,0],7*.3,delta=1e-12)
        for k in (1,2,-3):
            self.assertAlmostEqual(delta[k][0,0],0.,delta=1e-12)
        for ka,kb in ((1,-2),(-2,1),(2,-3)):
            np.testing.assert_allclose(j0_radial_kernel(r,ka,kb,parameters),0.,atol=2e-14)

    def test_long_radial_mode_common_kernel_on_gg_plus_ff(self):
        # Independent direct radial Eq.26-30 contraction, including two
        # Dirac components but common upper-component angular kernel.
        r,w,basis=radial_basis([1,-2],dimension=2,count=110)
        upper={k:np.column_stack((u,np.zeros_like(u))) for k,u in basis.items()}
        lower={k:np.column_stack((np.zeros_like(u),.2*u)) for k,u in basis.items()}
        anomalous={k:np.diag([.3,.1,.04,.07]) for k in basis}
        force=GognyD1SPairing(r,w,upper,basis_lower=lower,component_mode="long2010_radial")
        actual=force.apply(anomalous)
        for ka in basis:
            field=np.zeros((len(r),len(r)))
            for kb in basis:
                radial=(upper[kb]@anomalous[kb]@upper[kb].T
                        +lower[kb]@anomalous[kb]@lower[kb].T)
                field-=2*abs(kb)*j0_radial_kernel(r,ka,kb)*radial
            field*=w[:,None]*w[None,:]
            expected=upper[ka].T@field@upper[ka]+lower[ka].T@field@lower[ka]
            np.testing.assert_allclose(actual[ka],expected,atol=1e-14)
        # Reusing the general variational test with a lower-block variation
        # catches a missing FF contribution to the energy functional.
        q={k:np.diag([.1,-.2,.15,.1]) for k in basis}
        # E[K] is exactly quadratic: the centered derivative has no step
        # truncation error. Avoid subtractive roundoff on different BLAS builds.
        eps=1e-3
        numeric=(force.energy({k:anomalous[k]+eps*q[k] for k in basis})
                 -force.energy({k:anomalous[k]-eps*q[k] for k in basis}))/(2*eps)
        analytic=-sum(2*abs(k)*np.sum(actual[k]*q[k]) for k in basis)
        self.assertAlmostEqual(numeric,analytic,delta=2e-11)


if __name__ == "__main__":
    unittest.main()
