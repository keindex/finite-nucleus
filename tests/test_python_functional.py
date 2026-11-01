"""Production functionals agree across Python dense, low-rank and task paths."""

import unittest

import numpy as np

from finite_nucleus.functionals.functional import SphericalFunctional
from finite_nucleus.interactions.derivative_vertex import ExponentialRhoTensorExtension
from finite_nucleus.functionals.parallel_functional import make_spherical_functional
from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis


class PythonFunctionalTests(unittest.TestCase):
    @staticmethod
    def problem(parameter_set):
        space = DiracOscillatorBasis(
            16, shells=2, kappa_max=1, spacing=0.3, radius=12.0,
            parameter_set=parameter_set,
        )
        random = np.random.default_rng(419)
        normal = {}
        for species in (0, 1):
            for kappa, kinetic in space.kinetic.items():
                dim = len(kinetic)
                vectors, _ = np.linalg.qr(random.normal(size=(dim, dim)))
                normal[species, kappa] = (
                    vectors * np.linspace(0.0, 0.35, dim)
                ) @ vectors.T
        return space, normal

    def assert_fields_equal(self, left, right):
        self.assertEqual(left.backend, "python")
        self.assertEqual(right.backend, "python")
        for key in left.potentials:
            np.testing.assert_allclose(
                left.potentials[key], right.potentials[key], rtol=2e-11, atol=2e-9,
            )
        np.testing.assert_allclose(left.rearrangement, right.rearrangement, rtol=2e-11, atol=2e-9)
        self.assertAlmostEqual(left.energy_no_cm, right.energy_no_cm, delta=2e-8)
        for field in ("direct_energies", "exchange_energies"):
            left_energies, right_energies = getattr(left, field), getattr(right, field)
            self.assertEqual(left_energies.keys(), right_energies.keys())
            for key in left_energies:
                self.assertAlmostEqual(left_energies[key], right_energies[key], delta=2e-8)

    def test_dense_lowrank_and_parallel_fields(self):
        for parameter_set in ("PKO2", "PKO1", "PKA1"):
            with self.subTest(parameter_set=parameter_set):
                space, normal = self.problem(parameter_set)
                dense = SphericalFunctional(space, backend="python", fock_acceleration="dense")
                lowrank = SphericalFunctional(space, backend="python", fock_acceleration="lowrank")
                outer = make_spherical_functional(
                    space, backend="python", fock_acceleration="lowrank",
                    fock_outer_workers=2, threads=2,
                )
                try:
                    expected = dense.evaluate(normal)
                    self.assert_fields_equal(expected, lowrank.evaluate(normal))
                    self.assert_fields_equal(expected, outer.evaluate(normal))
                finally:
                    outer.close()

    def test_legacy_backend_names_report_python(self):
        space, normal = self.problem("PKO2")
        expected = SphericalFunctional(space, backend="python", fock_acceleration="dense").evaluate(normal)
        for backend in ("auto", "native", "fortran"):
            with self.subTest(backend=backend):
                result = SphericalFunctional(space, backend=backend, fock_acceleration="dense").evaluate(normal)
                self.assert_fields_equal(expected, result)

    def test_auto_uses_dense_python_plans(self):
        space, normal = self.problem("PKO1")
        automatic = SphericalFunctional(space, backend="python", fock_acceleration="auto")
        dense = SphericalFunctional(space, backend="python", fock_acceleration="dense")
        lowrank = SphericalFunctional(space, backend="python", fock_acceleration="lowrank")
        self.assertFalse(automatic.lowrank_exchange)
        self.assertTrue(lowrank.lowrank_exchange)
        self.assert_fields_equal(dense.evaluate(normal), automatic.evaluate(normal))

    def test_parallel_retains_omega_tensor_extension(self):
        space, normal = self.problem("PKO2")
        extension = ExponentialRhoTensorExtension(coupling0=0.7, a=0.3)
        serial = SphericalFunctional(
            space, backend="python", fock_acceleration="dense", omega_tensor_extension=extension,
        )
        outer = make_spherical_functional(
            space, backend="python", fock_acceleration="dense", omega_tensor_extension=extension,
            fock_outer_workers=2, threads=2,
        )
        try:
            expected = serial.evaluate(normal)
            self.assertNotEqual(expected.direct_energies["omega_vt"], 0.0)
            self.assert_fields_equal(expected, outer.evaluate(normal))
        finally:
            outer.close()

    def test_zero_outer_workers_is_rejected(self):
        space, _ = self.problem("PKO2")
        with self.assertRaises(ValueError):
            make_spherical_functional(space, fock_outer_workers=0, threads=2)

    def test_thread_budget_reports_actual_plan_and_pool_workers(self):
        space, _ = self.problem("PKO2")
        serial = make_spherical_functional(space, threads=8)
        self.assertEqual(serial.requested_thread_budget, 8)
        self.assertEqual(serial.inner_threads, 1)
        self.assertEqual(serial.outer_workers, 1)
        self.assertEqual({plan.threads for plan in serial.plans.values()}, {1})
        self.assertIsNone(getattr(serial, "_outer_executor", None))
        outer = make_spherical_functional(space, threads=8, fock_outer_workers=2)
        try:
            self.assertEqual(outer.requested_thread_budget, 8)
            self.assertEqual(outer.inner_threads, 1)
            self.assertEqual(outer.outer_workers, 2)
            self.assertEqual({plan.threads for plan in outer.plans.values()}, {1})
            self.assertEqual(outer._outer_executor._max_workers, 2)
        finally:
            outer.close()
        with self.assertRaises(ValueError):
            make_spherical_functional(space, threads=3, fock_outer_workers=2)

    def test_solver_results_record_requested_and_actual_threads(self):
        from finite_nucleus.solvers.spherical import solve_spherical
        from finite_nucleus.solvers.rhfb import solve_rhfb

        common = dict(
            parameter_set="DD-ME2", shells=4, kappa_max=3, spacing=0.24,
            radius=14.4, fock_scale=0.0, backend="python", threads=4,
            tolerance=2e-6,
        )
        for solver, options in (
            (solve_spherical, {"mode": "rh"}),
            (solve_rhfb, {"pairing_strength": 0.0}),
        ):
            with self.subTest(solver=solver.__name__):
                result, _, _ = solver(8, 8, **common, **options)
                self.assertEqual(result.settings["threads"], 4)
                self.assertEqual(result.settings["requested_thread_budget"], 4)
                self.assertEqual(result.settings["fock_outer_workers"], 1)
                self.assertEqual(result.settings["fock_inner_threads"], 1)


if __name__ == "__main__":
    unittest.main()
