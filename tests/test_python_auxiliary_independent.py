"""Independent Gaussian and antisymmetric-pair limits for Python Gogny ports."""

import unittest

import numpy as np
from scipy.special import eval_hermite, factorial, roots_hermite

from finite_nucleus.axial.axial_dirac_gogny_native import _cylindrical_gram, _xy_integrals, _xy_transform, gaussian_axis_integrals
from finite_nucleus.pairing.pairing import GognyParameters


class IndependentGaussianTests(unittest.TestCase):
    def test_axis_original_coordinate_quadrature(self):
        # This uses the original independent coordinates, without the production
        # center/relative rotation or its polynomial exactness argument.
        nmax, length, mu = 3, 1.7, 1.1
        x, w = roots_hermite(90)
        polynomial = np.stack([
            eval_hermite(n, x) / np.sqrt(2.0**n * factorial(n))
            for n in range(nmax + 1)
        ])
        gaussian = np.exp(-(length / mu)**2 * (x[:, None] - x[None, :])**2)
        result = gaussian_axis_integrals(nmax, length, mu)
        for i, j, k, l in ((0, 0, 0, 0), (0, 2, 1, 3), (3, 1, 2, 2), (3, 3, 3, 3)):
            expected = ((w * polynomial[i] * polynomial[k]) @ gaussian
                        @ (w * polynomial[j] * polynomial[l])) / np.pi
            self.assertAlmostEqual(result[i, j, k, l], expected, delta=2e-12)
        self.assertAlmostEqual(result[0, 0, 0, 0], (1 + 2 * length**2 / mu**2)**-0.5, places=14)
        np.testing.assert_allclose(result, result.transpose(2, 3, 0, 1), atol=2e-14)
        np.testing.assert_allclose(result, result.transpose(1, 0, 3, 2), atol=2e-14)

    def test_cylindrical_gaussian_unitary_and_identity_limit(self):
        labels, cartesian, transform, error = _xy_transform(3)
        self.assertLess(error, 2e-13)
        axis = gaussian_axis_integrals(3, 1.4, 1e10)
        spatial = _xy_integrals(axis, cartesian, transform)
        identity = np.eye(len(labels))
        np.testing.assert_allclose(spatial, np.einsum("ac,bd->abcd", identity, identity), atol=2e-13)
        # The Gaussian must conserve total cylindrical angular momentum.
        angular = np.asarray([label[1] for label in labels])
        forbidden = (angular[:, None, None, None] + angular[None, :, None, None]
                     != angular[None, None, :, None] + angular[None, None, None, :])
        finite = _xy_integrals(gaussian_axis_integrals(3, 1.4, 0.9), cartesian, transform)
        self.assertLess(np.max(np.abs(finite[forbidden])), 3e-14)

    def test_zero_shell_singlet_and_dirac_component_exchange(self):
        length, mu = 1.8, 0.9
        interaction = GognyParameters(mu=(mu,), W=(3.2,), B=(0.7,), H=(0.3,), M=(0.2,))
        # Upper/lower copies of the same 0s spin-up orbital. Their physical
        # lower i phase changes the exchanged GF pair endpoint sign.
        labels = [[0, 0, 0, 1, component] for component in (0, 1)]
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        gram, error = _cylindrical_gram(labels, pairs, length, interaction, 0)
        self.assertLess(error, 1e-14)
        spatial = (1 + 2 * length**2 / mu**2)**-1.5
        direct, spin_exchange = 3.2 - 0.3, 0.7 - 0.2
        expected = 2 * spatial * np.array([
            [direct - spin_exchange, 0, 0, 0],
            [0, direct, spin_exchange, 0],
            [0, spin_exchange, direct, 0],
            [0, 0, 0, direct - spin_exchange],
        ])
        np.testing.assert_allclose(gram, expected, atol=2e-14)
        np.testing.assert_allclose(gram, gram.T, atol=1e-15)

    def test_pair_gram_reciprocity_and_upper_restriction(self):
        labels = [[0, 0, 0, 1, 0], [1, 0, 0, 1, 0],
                  [0, 0, 1, -1, 0], [0, 0, 0, 1, 1]]
        pairs = [(a, b) for a in range(len(labels)) for b in range(len(labels))]
        interaction = GognyParameters(mu=(1.2,), W=(-4.0,), B=(0.8,), H=(-0.5,), M=(0.2,))
        gram, _ = _cylindrical_gram(labels, pairs, 1.5, interaction, 1)
        np.testing.assert_allclose(gram, gram.T, atol=5e-14)
        # Time reversal preserves the symmetric anomalous-matrix subspace.
        random = np.random.default_rng(71)
        kappa = random.normal(size=(len(labels), len(labels)))
        kappa = (kappa + kappa.T) * 0.5
        delta = (gram @ kappa.ravel()).reshape(kappa.shape)
        np.testing.assert_allclose(delta, delta.T, atol=5e-14)
        upper_pairs = [(a, b) for a in range(3) for b in range(3)]
        upper, _ = _cylindrical_gram(labels[:3], upper_pairs, 1.5, interaction, 1)
        selected = [pairs.index(pair) for pair in upper_pairs]
        np.testing.assert_allclose(gram[np.ix_(selected, selected)], upper, atol=5e-14)

    def test_axial_upper_agrees_with_spherical_full_spin_functional(self):
        from finite_nucleus.axial.axial_hartree import AxialHOBasis
        from finite_nucleus.axial.axial_gogny import AxialGognyPairing
        from finite_nucleus.pairing.pairing import GognyD1SPairing
        from finite_nucleus.basis.radial import ho_radial

        space = AxialHOBasis(16, shells=2, spacing=0.2, radius=12, angular_points=6)
        random = np.random.default_rng(77)
        source, radials = {}, {}
        for sectors in space.sectors.values():
            for kappa, (_i, _j, upper_count) in sectors.items():
                if upper_count and kappa not in source:
                    values = random.normal(size=(upper_count, upper_count))
                    source[kappa] = (values + values.T) * 0.1
                    ell = kappa if kappa > 0 else -kappa - 1
                    radials[kappa] = np.stack([
                        ho_radial(n, ell, space.r, space.b)[0] for n in range(upper_count)
                    ], axis=1)
        spherical = GognyD1SPairing(space.r, space.w, radials, component_mode="upper")
        expected = spherical.apply(source)
        axial_source = {key: np.zeros_like(h) for key, h in space.kinetic.items()}
        axial_expected = {key: np.zeros_like(h) for key, h in space.kinetic.items()}
        for key, sectors in space.sectors.items():
            for kappa, (i, _j, upper_count) in sectors.items():
                if upper_count:
                    axial_source[key][i:i + upper_count, i:i + upper_count] = source[kappa]
                    axial_expected[key][i:i + upper_count, i:i + upper_count] = expected[kappa]
        with AxialGognyPairing(space) as axial:
            actual = axial.apply(axial_source)
            for key in actual:
                np.testing.assert_allclose(actual[key], axial_expected[key], atol=5e-12)
            self.assertAlmostEqual(axial.energy(axial_source), spherical.energy(source), delta=1e-11)

    def test_full_dirac_energy_derivative_and_upper_restriction(self):
        from finite_nucleus.axial.axial_hartree import AxialHOBasis
        from finite_nucleus.axial.axial_gogny import AxialGognyPairing
        from finite_nucleus.axial.axial_dirac_gogny import AxialDiracGognyPairing

        space = AxialHOBasis(16, shells=2, spacing=0.2, radius=12, angular_points=6)
        random = np.random.default_rng(161)
        source, variation, upper_source = {}, {}, {}
        for key, h in space.kinetic.items():
            a, b = random.normal(size=(2, *h.shape))
            source[key] = (a + a.T) * 0.1
            variation[key] = (b + b.T) * 0.1
            upper_source[key] = np.zeros_like(h)
            indices = np.array([i + n for i, _j, count in space.sectors[key].values() for n in range(count)], dtype=int)
            upper_source[key][np.ix_(indices, indices)] = source[key][np.ix_(indices, indices)]
        with AxialDiracGognyPairing(space) as full, AxialGognyPairing(space) as upper:
            field = full.apply(source)
            step = 1e-5
            plus = {key: source[key] + step * variation[key] for key in source}
            minus = {key: source[key] - step * variation[key] for key in source}
            derivative = (full.energy(plus) - full.energy(minus)) / (2 * step)
            expected = -2 * sum(np.sum(variation[key] * field[key]) for key in source)
            self.assertAlmostEqual(derivative, expected, delta=5e-9)
            full_restricted, upper_field = full.apply(upper_source), upper.apply(upper_source)
            for key in upper_field:
                np.testing.assert_allclose(full_restricted[key], upper_field[key], atol=2e-11)


if __name__ == "__main__":
    unittest.main()
