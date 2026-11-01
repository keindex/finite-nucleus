"""Compiler-free Fock actions agree with explicit dense radial operators."""

import unittest

import numpy as np

from finite_nucleus.numerics.derivative_radial import radial_kernel
from finite_nucleus.numerics.lowrank_fock import FactorizedSource, LowRankPreparedFock, RadialRecurrenceCache, _FactorBlock, evaluate_grouped_fused_ragged
from finite_nucleus.numerics.native import PreparedFock, backend_info, project_local


class PythonKernelTests(unittest.TestCase):
    @staticmethod
    def problem(nr=9, dim=3, mass=0.7, cusp=True, empty=False):
        random = np.random.default_rng(417 + nr)
        r = 0.2 * np.arange(1, nr + 1)
        w = np.full(nr, 0.2)
        w[-1] *= 0.5
        basis = random.normal(size=(2, nr, dim))
        labels = tuple((ell, left, right) for ell in (0, 2)
                       for left in ("I", "R", "D") for right in ("I", "R", "D"))
        propagators = np.asarray([
            radial_kernel(r, w, ell, mass, left, right, cusp_correction=cusp)
            for ell, left, right in labels
        ])
        indices = np.asarray([
            (group, label, output, left, target, right)
            for group in (0, 1) for label in range(len(labels))
            for output, left, target, right in ((0, 0, 1, 0), (1, 1, 1, 0), (1, 0, 0, 1))
        ], dtype=np.int32).reshape(-1, 6)
        if empty:
            indices = np.empty((0, 6), dtype=np.int32)
        coefficients = random.normal(size=len(indices))
        source = FactorizedSource(tuple(
            _FactorBlock(random.normal(size=(2, nr, rank)), np.array([0.7, -0.2, 0.0])[:rank])
            for rank in (3, 0)
        ))
        density = np.asarray([
            np.einsum("arq,q,bsq->abrs", block.orbitals, block.occupations, block.orbitals)
            for block in source.blocks
        ])
        args = (basis, propagators, indices, coefficients, w)
        lowrank = LowRankPreparedFock(*args, scale=-2.3, radial_labels=labels,
                                     recurrence_cache=RadialRecurrenceCache(r, w, cusp_correction=cusp),
                                     mass=mass, backend="python")
        dense = PreparedFock(*args, scale=-2.3, backend="python")
        left, right = random.normal(size=(2, nr))
        return lowrank, dense, source, density, left, right

    def test_dense_grouped_fused_and_term_actions(self):
        for mass in (0.0, 0.7, 3.5):
            for cusp in (False, True):
                with self.subTest(mass=mass, cusp=cusp):
                    lowrank, dense, source, density, left, right = self.problem(mass=mass, cusp=cusp)
                    expected = dense(density, left, right)
                    for grouped, fused in ((True, True), (True, False), (False, False)):
                        lowrank._lowrank_grouped_ready = grouped
                        lowrank._lowrank_grouped_fused_ready = fused
                        for actual, wanted in zip(lowrank(source, left, right), expected):
                            np.testing.assert_allclose(actual, wanted, rtol=5e-12, atol=1e-9)

    def test_ragged_and_empty_plans(self):
        problems = [self.problem(nr=8, dim=2), self.problem(nr=11, dim=4), self.problem(empty=True)]
        records = [(plan, source, left, right) for plan, _, source, _, left, right in problems]
        for actual, (_, dense, _, density, left, right) in zip(
                evaluate_grouped_fused_ragged(records, threads=2), problems):
            for value, wanted in zip(actual, dense(density, left, right)):
                np.testing.assert_allclose(value, wanted, rtol=5e-12, atol=1e-9)
        self.assertEqual(evaluate_grouped_fused_ragged([], threads=1), ())

    def test_backend_aliases_and_local_projection(self):
        lowrank, dense, source, density, left, _ = self.problem()
        expected = dense(density, left)
        for alias in ("auto", "python", "native", "fortran"):
            plan = PreparedFock(dense.basis, dense.propagators, dense.indices, dense.coefficients,
                                dense.w, scale=dense.scale, backend=alias)
            self.assertEqual(plan.backend, "python")
            for value, wanted in zip(plan(density, left), expected):
                np.testing.assert_allclose(value, wanted, rtol=1e-14, atol=1e-13)
            diagonal = np.stack((left, -left))
            wanted = sum(b.T @ ((dense.w * d)[:, None] * b)
                         for b, d in zip(dense.basis, diagonal))
            np.testing.assert_allclose(project_local(dense.basis, dense.w, diagonal, backend=alias), wanted)
        self.assertEqual(backend_info()["backend"], "python")
        self.assertIsNone(backend_info()["library"])


if __name__ == "__main__":
    unittest.main()
