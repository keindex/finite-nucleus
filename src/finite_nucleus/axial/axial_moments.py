"""Exact finite HO product space for local density/projection, without grid BLAS.

Products of two NF+1 HO functions are polynomials of degree <=2NF+2
times exp(-r^2/b^2). Axial even products therefore span only (NF+2)(NF+3)/2
HO multipoles of oscillator length b/sqrt(2). Gaussian auxiliary integration
builds their operator coefficients; physical fields retain the original grid.
"""
import numpy as np
from scipy.special import roots_genlaguerre, roots_legendre, eval_legendre
from finite_nucleus.basis.radial import ho_radial
from finite_nucleus.basis.spherical_angular import orbital_l, spinor_spherical_harmonic
from finite_nucleus.numerics.native import project_local


class AxialLocalMoments:
    def __init__(self, space, *, backend='python'):
        self.space, self.backend = space, backend
        N, b = space.shells, space.b
        self.labels = [(n, l) for l in range(0, 2*N+3, 2) for n in range(N+2-l//2)]
        self.functions = self._functions(space.r, space.mu)
        # Auxiliary integration is analytic Gaussian quadrature, independent
        # of the physical radial grid, finite box and field values.
        x, wx = roots_genlaguerre(2*N+4, .5)
        mu, wm = roots_legendre(2*N+4)
        r = b*np.sqrt(x/2)
        weights = (2*np.pi*b**3/(4*np.sqrt(2))*wx[:, None]*wm[None, :]*np.exp(x[:, None])).ravel()
        functions = self._functions(r, mu)
        self.coefficients = {}
        for key, sectors in space.sectors.items():
            dim = len(space.kinetic[key])
            waves = np.zeros((4, len(r), len(mu), dim))
            for k, (i, j, nu) in sectors.items():
                for component, kk, count, first in ((0, k, nu, i), (2, -k, j-i-nu, i+nu)):
                    angular = spinor_spherical_harmonic(kk, key[0], np.arccos(mu), np.zeros_like(mu)).real
                    for n in range(count):
                        radial = ho_radial(n, orbital_l(kk), r, b)[0]/r
                        waves[component:component+2, :, :, first+n] = np.moveaxis(radial[:, None, None]*angular[None, :, :], -1, 0)
            coeff = []
            for component, (indices, _) in enumerate(space.compact[key]):
                mat = np.zeros((len(self.labels), len(indices), len(indices)))
                if len(indices):
                    # Use basic slicing before advanced indexing to preserve axes.
                    values = np.ascontiguousarray(waves[2*component:2*component+2].reshape(2, -1, dim)[:, :, indices])
                    for q, field in enumerate(functions):
                        mat[q] = project_local(values, weights, np.array([field.ravel(), field.ravel()]), backend=backend)
                coeff.append((indices, mat))
            self.coefficients[key] = coeff
        self.weighted_functions = self.functions.reshape(len(self.labels), -1)*space.volume_w.ravel()

    def _functions(self, r, mu):
        return np.array([ho_radial(n, l, r, self.space.b/np.sqrt(2))[0][:, None]/r[:, None]
                         *np.sqrt((2*l+1)/(4*np.pi))*eval_legendre(l, mu)[None, :] for n, l in self.labels])

    def density(self, key, rho):
        coefficients = np.zeros((2, len(self.labels)))
        for component, (indices, matrices) in enumerate(self.coefficients[key]):
            if len(indices):
                coefficients[component] = matrices.reshape(len(self.labels), -1) @ rho[np.ix_(indices, indices)].ravel()
        return coefficients

    def project(self, key, upper, lower):
        fields = np.array([np.broadcast_to(v, self.space.shape).ravel() for v in (upper, lower)])
        moments = fields @ self.weighted_functions.T
        return self.project_moments(key, moments)

    def project_many(self, upper, lower):
        fields = np.array([np.broadcast_to(v, self.space.shape).ravel() for v in (upper, lower)])
        moments = fields @ self.weighted_functions.T
        return {key: self.project_moments(key, moments) for key in self.coefficients}

    def project_moments(self, key, moments):
        result = np.zeros_like(self.space.kinetic[key])
        for component, (indices, matrices) in enumerate(self.coefficients[key]):
            if len(indices):
                result[np.ix_(indices, indices)] = (moments[component] @ matrices.reshape(len(self.labels), -1)).reshape(len(indices), len(indices))
        return result
