"""Angular factors for a spherical Dirac Hartree-Fock exchange kernel.

The radial convention is (G Omega_kappa, i F Omega_-kappa)/r.  Omega uses
Condon--Shortley spherical harmonics and the spin-1/2 Clebsch--Gordan
coefficients in Szmytkowski, J. Math. Chem. 42, 397 (2007), Eq. (2.1.7),
https://doi.org/10.1007/s10910-006-9110-0 (arXiv:1011.3433).
In this convention (sigma . rhat) Omega_kappa = -Omega_-kappa.

This module integrates the angular functions directly; it has no radial
basis, coupling constants, propagators, isospin factors or occupancy factors.
The sum over m_c covers a complete occupied j_c multiplet once.  For a
partially occupied spherical shell, multiply by its occupation per m_c.
"""

from functools import lru_cache
from numbers import Integral

import numpy as np
from numpy.polynomial.legendre import leggauss

try:
    from scipy.special import sph_harm_y as _scipy_harmonic
except ImportError:  # SciPy 1.10--1.14 compatibility.
    from scipy.special import sph_harm as _old_scipy_harmonic

    def _scipy_harmonic(ell, order, theta, phi):
        return _old_scipy_harmonic(order, ell, phi, theta)


def _valid_kappa(kappa):
    if isinstance(kappa, bool) or not isinstance(kappa, Integral) or kappa == 0:
        raise ValueError("kappa must be a nonzero integer.")
    return int(kappa)


def orbital_l(kappa: int) -> int:
    """Orbital l of Omega_kappa: kappa for kappa>0, -kappa-1 otherwise."""
    kappa = _valid_kappa(kappa)
    return kappa if kappa > 0 else -kappa - 1


def _valid_twice_m(kappa, twice_m):
    twice_j = 2 * abs(kappa) - 1
    if (isinstance(twice_m, bool) or not isinstance(twice_m, Integral)
            or abs(twice_m) > twice_j or (twice_j - twice_m) % 2):
        raise ValueError("twice_m must be an odd integer between -2*j and 2*j.")
    return int(twice_m)


def spinor_spherical_harmonic(kappa: int, twice_m: int, theta, phi):
    """Return Omega_kappa,m(theta,phi), shape broadcast(theta,phi)+(2,).

    theta is colatitude and phi azimuth, in radians.  twice_m is the integer
    2*m; using it avoids ambiguous rounding of half-integer quantum numbers.
    For kappa<0 the two CG coefficients are positive.  For kappa>0 the
    spin-up coefficient is negative and the spin-down coefficient positive.
    """
    kappa = _valid_kappa(kappa)
    twice_m = _valid_twice_m(kappa, twice_m)
    ell = orbital_l(kappa)
    theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
    result = np.zeros(theta.shape + (2,), dtype=complex)
    m = 0.5 * twice_m
    coefficients = (
        (-1.0 if kappa > 0 else 1.0) * np.sqrt((kappa + 0.5 - m) / (2 * kappa + 1)),
        np.sqrt((kappa + 0.5 + m) / (2 * kappa + 1)),
    )
    for spin, order in enumerate(((twice_m - 1) // 2, (twice_m + 1) // 2)):
        # Highest/lowest-weight states can have a zero CG coefficient and an
        # out-of-range harmonic order; do not evaluate that harmonic.
        if abs(order) <= ell and coefficients[spin] != 0.0:
            result[..., spin] = coefficients[spin] * _scipy_harmonic(ell, order, theta, phi)
    return result


def _sphere_grid(n_theta, n_phi):
    costheta, weights = leggauss(n_theta)
    theta, phi = np.meshgrid(
        np.arccos(costheta), 2.0 * np.pi * np.arange(n_phi) / n_phi, indexing="ij",
    )
    angular_weights = np.broadcast_to(weights[:, None], theta.shape) * (2.0 * np.pi / n_phi)
    return theta.ravel(), phi.ravel(), angular_weights.ravel()


def _dirac_components(kappa, twice_m, theta, phi):
    components = np.zeros((2, theta.size, 4), dtype=complex)
    components[0, :, :2] = spinor_spherical_harmonic(kappa, twice_m, theta, phi)
    components[1, :, 2:] = 1j * spinor_spherical_harmonic(-kappa, twice_m, theta, phi)
    return components


def _vertices(kind):
    if kind == "sigma":
        return np.diag([1.0, 1.0, -1.0, -1.0])[None, :, :], np.ones(1)
    pauli = np.array([
        [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]],
    ], dtype=complex)
    vertices = np.zeros((4, 4, 4), dtype=complex)
    vertices[0] = np.eye(4)
    vertices[1:, :2, 2:] = pauli
    vertices[1:, 2:, :2] = pauli
    return vertices, np.array([1.0, -1.0, -1.0, -1.0])


@lru_cache(maxsize=256)
def _coefficients_cached(kappa_a, kappa_c, kind, twice_m_a, n_theta, n_phi):
    lmax = abs(kappa_a) + abs(kappa_c)
    theta, phi, weights = _sphere_grid(n_theta, n_phi)
    u_a = _dirac_components(kappa_a, twice_m_a, theta, phi)
    twice_j_c = 2 * abs(kappa_c) - 1
    u_c = np.stack([
        _dirac_components(kappa_c, twice_m_c, theta, phi)
        for twice_m_c in range(-twice_j_c, twice_j_c + 1, 2)
    ])
    vertices, metric = _vertices(kind)
    # v=vertex, m=m_c, a/c=upper-lower components, p=angular grid point.
    transition_density = np.einsum(
        "api,vij,mcpj->vmacp", u_a.conj(), vertices, u_c, optimize=True,
    )
    harmonics = np.stack([
        _scipy_harmonic(ell, order, theta, phi)
        for ell in range(lmax + 1) for order in range(-ell, ell + 1)
    ])
    transitions = np.einsum(
        "kp,vmacp,p->vmkac", harmonics.conj(), transition_density, weights, optimize=True,
    )
    result = np.zeros((lmax + 1, 2, 2, 2, 2), dtype=complex)
    for ell in range(lmax + 1):
        t = transitions[:, :, ell * ell:(ell + 1) * (ell + 1)]
        result[ell] = np.einsum("v,vmkac,vmkbd->acbd", metric, t, t.conj(), optimize=True)
    result.setflags(write=False)
    return result


def angular_coefficients(kappa_a: int, kappa_c: int, channel: str, *,
                         twice_m_a=None, n_theta=None, n_phi=None) -> np.ndarray:
    """Return C[L,sa,sc,sb,sd] = sum(metric*T[sa,sc]*conj(T[sb,sd])).

    T = integral dOmega Y_LM* U_a,sa^dagger vertex U_c,sc, with
    U_0=(Omega_kappa,0), U_1=(0,i*Omega_-kappa).  The sums run over every
    m_c, M and vertex.  sa/sc/sb/sd are 0 for upper, 1 for lower components.

    sigma uses beta. omega, rho and coulomb all use (I,alpha_x,alpha_y,
    alpha_z) with metric (+1,-1,-1,-1).  Thus coulomb means the full static
    vector contraction, including spatial currents.  The overall exchange
    sign is EXCLUDED: the radial solver must apply + for sigma and - for
    omega/rho/coulomb.  Isospin and electric charge factors are also excluded.

    The default fixes m_a=j_a.  Lmax=|kappa_a|+|kappa_c| is the largest
    orbital sum across upper/lower components; selection-forbidden entries
    are numerical zeros.  Gauss--Legendre cos(theta) and uniform phi grids
    integrate the finite harmonic products.  The optional quantum number
    and grid orders support independent invariance/convergence checks.
    Returns a fresh complex array; cached coefficients cannot be mutated.
    """
    kappa_a, kappa_c = _valid_kappa(kappa_a), _valid_kappa(kappa_c)
    name = channel.strip().lower()
    if name not in ("sigma", "omega", "rho", "coulomb"):
        raise ValueError("channel must be sigma, omega, rho, or coulomb.")
    kind = "sigma" if name == "sigma" else "vector"
    twice_m_a = _valid_twice_m(kappa_a, 2 * abs(kappa_a) - 1 if twice_m_a is None else twice_m_a)
    lmax = abs(kappa_a) + abs(kappa_c)
    n_theta = max(12, 2 * lmax + 4) if n_theta is None else n_theta
    n_phi = max(24, 4 * lmax + 5) if n_phi is None else n_phi
    for order in (n_theta, n_phi):
        if isinstance(order, bool) or not isinstance(order, Integral) or order < 2:
            raise ValueError("Angular quadrature orders must be integers >= 2.")
    return _coefficients_cached(kappa_a, kappa_c, kind, twice_m_a, int(n_theta), int(n_phi)).copy()
