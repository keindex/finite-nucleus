"""Analytic BCS limits and invariant checks for full off-diagonal HFB."""

import unittest

import numpy as np

from finite_nucleus.pairing.bogoliubov import solve_bogoliubov


class BogoliubovTests(unittest.TestCase):
    def test_one_level_bcs_analytic_gap_and_number(self):
        energy, gap, occupation = 1.7, 0.8, 0.3
        result = solve_bogoliubov({-1: (np.array([[energy]]), np.array([[gap]]))}, 2*occupation)
        state = result["blocks"][-1]
        xi = gap*(1-2*occupation)/(2*np.sqrt(occupation*(1-occupation)))
        self.assertAlmostEqual(result["chemical_potential"], energy-xi, delta=1e-11)
        self.assertAlmostEqual(state["rho"][0, 0], occupation, delta=1e-12)
        self.assertAlmostEqual(state["kappa"][0, 0], np.sqrt(occupation*(1-occupation)), delta=1e-12)
        self.assertAlmostEqual(state["quasiparticle_energies"][0], np.hypot(xi, gap), delta=1e-11)

    def test_two_level_bcs_analytic_symmetric_spectrum(self):
        energies, gap = np.array([-1.2, 1.2]), 0.7
        result = solve_bogoliubov({-1: (np.diag(energies), gap*np.eye(2))}, 2)
        state = result["blocks"][-1]
        excitation = np.sqrt(energies**2+gap**2)
        self.assertAlmostEqual(result["chemical_potential"], 0, delta=1e-12)
        np.testing.assert_allclose(state["rho"], np.diag((1-energies/excitation)/2), atol=1e-12)
        np.testing.assert_allclose(state["kappa"], np.diag(gap/(2*excitation)), atol=1e-12)

    @staticmethod
    def offdiagonal_problem():
        return {-1: (np.array([[-1.8, .15, 0], [.15, .4, .22], [0, .22, 2.1]]),
                     np.array([[.8, .19, -.08], [.19, .6, .13], [-.08, .13, .45]])),
                -2: (np.array([[-.6, .12], [.12, 1.5]]), np.array([[.7, -.16], [-.16, .5]]))}

    def test_offdiagonal_hfb_number_projector_and_particle_hole_pairs(self):
        blocks = self.offdiagonal_problem()
        result = solve_bogoliubov(blocks, 6.2)
        self.assertLess(abs(result["number_error"]), 1e-10)
        self.assertLess(result["idempotency_error"], 2e-13)
        self.assertLess(result["commutator_error_mev"], 2e-12)
        self.assertLess(result["particle_hole_symmetry_error_mev"], 2e-12)
        for kappa, state in result["blocks"].items():
            np.testing.assert_allclose(state["rho"], state["V"]@state["V"].T, atol=1e-13)
            np.testing.assert_allclose(state["kappa"], state["V"]@state["U"].T, atol=1e-13)
            np.testing.assert_allclose(state["spectrum"], -state["spectrum"][::-1], atol=2e-12)
            self.assertGreater(np.linalg.norm(blocks[kappa][0]@state["rho"]-state["rho"]@blocks[kappa][0]), 1e-4)

    def test_real_orthogonal_basis_covariance(self):
        blocks = self.offdiagonal_problem()
        original = solve_bogoliubov(blocks, 6.2)
        random = np.random.default_rng(78412)
        rotations = {k: np.linalg.qr(random.normal(size=h.shape))[0] for k, (h, delta) in blocks.items()}
        rotated = {k: (rotations[k]@h@rotations[k].T, rotations[k]@delta@rotations[k].T) for k, (h, delta) in blocks.items()}
        result = solve_bogoliubov(rotated, 6.2)
        self.assertAlmostEqual(result["chemical_potential"], original["chemical_potential"], delta=1e-12)
        for k, rotation in rotations.items():
            for key in ("rho", "kappa"):
                np.testing.assert_allclose(result["blocks"][k][key], rotation@original["blocks"][k][key]@rotation.T, atol=2e-13)

    def test_zero_pairing_closed_shell_hartree_fock_limit(self):
        h = np.diag([-2., .7])
        result = solve_bogoliubov({-1: (h, np.zeros_like(h))}, 2)
        state = result["blocks"][-1]
        np.testing.assert_allclose(state["rho"], np.diag([1., 0.]), atol=0)
        np.testing.assert_allclose(state["kappa"], np.zeros_like(h), atol=0)
        np.testing.assert_allclose(state["U"]@state["U"].T+state["V"]@state["V"].T, np.eye(2), atol=0)
        self.assertAlmostEqual(result["chemical_potential"], -.65)
        self.assertEqual(result["root_iterations"], 0)
        self.assertFalse(result["is_ensemble"])

    def test_zero_pairing_open_shell_equal_filling(self):
        result = solve_bogoliubov({-2: (np.array([[-1.]]), np.zeros((1, 1)))}, 2)
        state = result["blocks"][-2]
        self.assertEqual(state["rho"][0, 0], .5)
        self.assertEqual(state["kappa"][0, 0], 0)
        self.assertIsNone(state["U"])
        self.assertIsNone(state["V"])
        self.assertEqual(result["idempotency_error"], .25)
        self.assertEqual(result["number_error"], 0)
        self.assertTrue(result["is_ensemble"])

    def test_normal_degenerate_subspace_gets_uniform_occupation(self):
        h = np.diag([-1., -1., 2.])
        result = solve_bogoliubov({-1: (h, np.zeros_like(h))}, 2)
        np.testing.assert_allclose(result["blocks"][-1]["rho"], np.diag([.5, .5, 0]), atol=0)
        for target, expected in ((0, np.zeros((3, 3))), (6, np.eye(3))):
            state = solve_bogoliubov({-1: (h, np.zeros_like(h))}, target)
            np.testing.assert_allclose(state["blocks"][-1]["rho"], expected, atol=0)

    def test_mixed_paired_and_normal_number_crossing(self):
        # At lambda=0, the paired block contains 1 particle, and the normal
        # fourfold level must contain 2: total 3 requires an ensemble there.
        blocks = {-1: (np.array([[0.]]), np.array([[.7]])),
                  -2: (np.array([[0.]]), np.array([[0.]]))}
        result = solve_bogoliubov(blocks, 3)
        self.assertAlmostEqual(result["chemical_potential"], 0, delta=1e-12)
        self.assertAlmostEqual(result["blocks"][-2]["rho"][0, 0], .5, delta=1e-12)
        self.assertLess(abs(result["number_error"]), 1e-12)
        self.assertTrue(result["is_ensemble"])


if __name__ == "__main__":
    unittest.main()
