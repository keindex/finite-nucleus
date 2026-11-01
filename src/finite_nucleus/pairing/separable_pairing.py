"""Translationally invariant Tian-Ma-Ring singlet pairing in a spherical HO.

V = -G delta(R-R') P(s) P(s') (1-P_sigma)/2,
P(s) = (4 pi a^2)^(-3/2) exp(-s^2/(4 a^2)).
Only large Dirac components participate. This is a separate interaction,
fitted to D1S nuclear-matter gaps, not the full Gogny D1S force.

Independent coordinate-space construction: integrate the spin-singlet pair
amplitude over relative distance and angle, then factor the CM integral.
Gaussian weights are extracted analytically. The remaining HO polynomials
are integrated exactly (up to rounding) with finite Gaussian quadratures;
no Talmi-Moshinsky implementation or vendor code is used.
See docs/tmr_rhb_validation.md for conventions and external verification.
"""
from collections.abc import Mapping
from time import perf_counter
import numpy as np
from scipy.special import eval_genlaguerre, eval_legendre, gammaln, roots_genlaguerre, roots_legendre
from finite_nucleus.basis.spherical_angular import orbital_l


class SeparablePairing:
    def __init__(self, oscillator_length, blocks, *, strength=1., G=728.,
                 a_squared=.415, quadrature_order=None):
        """blocks[kappa]=(number of upper radial states, full Dirac dimension).

        Defaults match the exact DIRHBS source values G=728, a^2=.415 fm^2.
        Radial states use positive-normalization Laguerre HO functions.
        """
        started = perf_counter()
        if (not all(np.isfinite(v) for v in (oscillator_length, strength, G, a_squared))
                or min(oscillator_length, G, a_squared) <= 0 or strength < 0):
            raise ValueError("Require b,G,a^2>0 and strength>=0, all finite")
        if not isinstance(blocks, Mapping) or not blocks:
            raise ValueError("Nonempty kappa block mapping required")
        for k, dims in blocks.items():
            if (isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k == 0
                    or len(dims) != 2 or any(isinstance(d, bool) or not isinstance(d, (int, np.integer)) for d in dims)
                    or not 0 < dims[0] <= dims[1]):
                raise ValueError("Require nonzero integer kappa and 0<upper<=dimension")
        self.blocks = dict(blocks)
        self.dimensions = {k: dims[1] for k, dims in blocks.items()}
        self.b, self.G, self.a_squared, self.strength = map(float, (oscillator_length, G, a_squared, strength))
        max_shell = max(2*(nu-1)+orbital_l(k) for k, (nu, _) in blocks.items())
        # Pair amplitude has degree <= max_shell in R^2. Its square therefore
        # needs max_shell+1 Gauss-Laguerre points. Same conservative count for
        # the relative and angular integrals (the latter degree <=max_shell).
        order = max_shell+1 if quadrature_order is None else quadrature_order
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < max_shell+1:
            raise ValueError("Quadrature order must be integer >= max_shell+1")
        self.order = int(order)
        x, wx = roots_genlaguerre(order, .5)
        mu, wm = roots_legendre(order)
        b = self.b
        ae = np.sqrt(a_squared*b*b/(a_squared+b*b))
        R = b*np.sqrt(x[:, None, None]/2)
        s = 2*ae*np.sqrt(x[None, :, None])
        u = mu[None, None, :]
        r1sq = (R*R+s*s/4+R*s*u)/b**2
        r2sq = (R*R+s*s/4-R*s*u)/b**2
        product = np.sqrt(r1sq*r2sq)
        angle = np.clip((R*R-s*s/4)/b**2/product, -1., 1.)
        inner_weight = wx[None, :, None]*wm[None, None, :]
        norm_pair = (ae/np.sqrt(a_squared))**3/(4*np.pi*np.sqrt(np.pi))
        outer_weight = np.sqrt(np.pi*b**3/np.sqrt(2)*wx)
        self.factors = {}
        cache = {}
        for k, (nu, _) in self.blocks.items():
            l = orbital_l(k)
            if (l, nu) not in cache:
                angular = product**l*eval_legendre(l, angle)*inner_weight
                norms = np.exp(.5*(np.log(2)+gammaln(np.arange(nu)+1)
                                    -gammaln(np.arange(nu)+l+1.5)))/b**1.5
                p1 = np.array([eval_genlaguerre(n, l+.5, r1sq) for n in range(nu)])
                p2 = np.array([eval_genlaguerre(n, l+.5, r2sq) for n in range(nu)])
                factor = np.empty((order, nu, nu))
                for i in range(nu):
                    for j in range(i+1):
                        v = np.sum(angular*p1[i]*p2[j], axis=(1, 2))
                        factor[:, i, j] = factor[:, j, i] = (
                            outer_weight*norm_pair*norms[i]*norms[j]*v)
                cache[l, nu] = factor
            self.factors[k] = cache[l, nu]
        self.setup_seconds = perf_counter()-started

    def _validated(self, matrices):
        if not isinstance(matrices, Mapping) or matrices.keys() != self.blocks.keys():
            raise ValueError("Matrices must contain exactly the constructor's blocks")
        result = {}
        for k, d in self.dimensions.items():
            value = matrices[k]
            if np.iscomplexobj(value):
                raise ValueError("Real symmetric matrices required")
            value = np.asarray(value, dtype=float)
            if (value.shape != (d, d) or not np.all(np.isfinite(value))
                    or not np.allclose(value, value.T, atol=1e-11, rtol=1e-10)):
                raise ValueError(f"Invalid real symmetric matrix for kappa={k}")
            result[k] = (value+value.T)*.5
        return result

    def apply(self, kappa_blocks):
        blocks = self._validated(kappa_blocks)
        source = np.zeros(self.order)
        for k, (nu, _) in self.blocks.items():
            source += abs(k)*(self.factors[k].reshape(self.order, -1) @ blocks[k][:nu, :nu].ravel())
        source *= self.G*self.strength
        result = {}
        for k, (nu, dim) in self.blocks.items():
            delta = np.zeros((dim, dim))
            delta[:nu, :nu] = (source @ self.factors[k].reshape(self.order, -1)).reshape(nu, nu)
            result[k] = delta
        return result

    def energy(self, kappa_blocks, delta_blocks=None):
        blocks = self._validated(kappa_blocks)
        deltas = self.apply(blocks) if delta_blocks is None else self._validated(delta_blocks)
        return float(-sum(abs(k)*np.sum(blocks[k]*deltas[k]) for k in self.blocks))

    def settings(self):
        return {"pairing_force": "Tian-Ma-Ring separable singlet", "pairing_G_mev_fm3": self.G,
                "pairing_a_squared_fm2": self.a_squared, "pairing_quadrature_order": self.order,
                "pairing_kernel_setup_seconds": self.setup_seconds}
