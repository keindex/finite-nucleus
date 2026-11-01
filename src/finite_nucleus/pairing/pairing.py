"""Finite-range Gogny D1S antisymmetric J=0 pairing in spherical radial bases.

This is a genuine nonlocal HFB functional, not a diagonal BCS prescription.
The input anomalous matrix is real symmetric, per magnetic substate, in a
physical time-reversed block.  With H=[[h-lambda,Delta],[Delta,-h+lambda]],
kappa=V U.T and an attractive interaction give a positive Delta.

Both S=0 and S=1 components of the antisymmetric like-particle J=0 pair
are included by default.  ``spin_channel='singlet'`` isolates S=0.
``component_mode='long2010_radial'`` implements the common radial field
acting on GG+FF in Long et al., PRC 81, 024308, Eqs. (26-30), using the
large-component angular quantum numbers.  The diagnostic ``upper`` omits FF.
See docs/rhfb_theory.md for the derivation and the scope of this distinction.
"""

from dataclasses import dataclass
from functools import lru_cache
from collections.abc import Mapping

import numpy as np
from numpy.polynomial.legendre import legmul, legder
from scipy.special import ive

from finite_nucleus.basis.spherical_angular import orbital_l


@dataclass(frozen=True)
class GognyParameters:
    """Central finite-range coefficients; distances fm, strengths MeV.

    D1S values: Warda et al., PRC 66, 014310 (2002), Eq. (2),
    https://arxiv.org/abs/nucl-th/0203057.
    No density-dependent, spin-orbit or Coulomb term is included here.
    """

    mu: tuple = (0.7, 1.2)
    W: tuple = (-1720.30, 103.639)
    B: tuple = (1300.0, -163.483)
    H: tuple = (-1813.53, 162.812)
    M: tuple = (1397.60, -223.934)

    def __post_init__(self):
        arrays = [np.asarray(getattr(self, name), dtype=float)
                  for name in ("mu", "W", "B", "H", "M")]
        if (any(x.ndim != 1 for x in arrays) or not len(arrays[0])
                or any(x.shape != arrays[0].shape for x in arrays)
                or any(not np.all(np.isfinite(x)) for x in arrays)
                or np.any(arrays[0] <= 0)):
            raise ValueError("Gogny coefficients must be equal-length finite vectors, mu>0.")
        for name, values in zip(("mu", "W", "B", "H", "M"), arrays):
            object.__setattr__(self, name, tuple(float(x) for x in values))

    @property
    def singlet_strengths(self):
        """W-B-H+M: P_sigma=-1, P_tau=+1 for like-particle S=0."""
        return np.asarray(self.W) - np.asarray(self.B) - np.asarray(self.H) + np.asarray(self.M)

    @property
    def triplet_strengths(self):
        """W+B-H-M: P_sigma=+1, P_tau=+1 for like-particle S=1."""
        return np.asarray(self.W) + np.asarray(self.B) - np.asarray(self.H) - np.asarray(self.M)


D1S = GognyParameters()


@lru_cache(maxsize=None)
def _legendre_product(ell_a, ell_b, triplet=False):
    a, b = np.zeros(ell_a + 1), np.zeros(ell_b + 1)
    a[-1], b[-1] = 1.0, 1.0
    # Polynomial multiplication is exact apart from floating-point rounding.
    if triplet:
        # (1-z^2) P'_la(z) P'_lb(z), with 1-z^2 = 2/3 (P_0-P_2).
        coefficients = legmul(legmul(legder(a), legder(b)), [2/3, 0.0, -2/3])
    else:
        coefficients = legmul(a, b)
    return tuple((ell, float(c)) for ell, c in enumerate(coefficients) if abs(c) > 1e-15)


def _radial_kernel(r, ell_a, ell_b, parameters, triplet):
    if (isinstance(ell_a, bool) or isinstance(ell_b, bool)
            or int(ell_a) != ell_a or int(ell_b) != ell_b
            or ell_a < 0 or ell_b < 0):
        raise ValueError("Orbital angular momenta must be nonnegative integers.")
    r = np.asarray(r, dtype=float)
    if r.ndim != 1 or np.any(r < 0) or not np.all(np.isfinite(r)):
        raise ValueError("r must be a finite, nonnegative one-dimensional radial grid.")
    ell_a, ell_b = int(ell_a), int(ell_b)
    difference2 = (r[:, None] - r[None, :]) ** 2
    product = 2.0 * r[:, None] * r[None, :]
    result = np.zeros_like(product)
    strengths = parameters.triplet_strengths if triplet else parameters.singlet_strengths
    for mu, coefficient in zip(parameters.mu, strengths):
        t = product / mu**2
        positive = t > 0.0
        angular = np.zeros_like(t)
        for ell, weight in _legendre_product(ell_a, ell_b, triplet):
            scaled_spherical_i = np.zeros_like(t)
            scaled_spherical_i[positive] = (
                np.sqrt(np.pi / (2.0 * t[positive])) * ive(ell + 0.5, t[positive])
            )
            if ell == 0:
                scaled_spherical_i[~positive] = 1.0
            angular += (2.0 * weight) * scaled_spherical_i
        result += coefficient * np.exp(-difference2 / mu**2) * angular
    return result


def singlet_radial_kernel(r, ell_a, ell_b, parameters=D1S):
    """Integral dz P_la P_lb V_S0, without j degeneracies or radial weights.

    Analytic angular integration with scaled Bessel functions resolves the
    narrow forward Gaussian at large r and avoids overflow; result in MeV.
    """
    return _radial_kernel(r, ell_a, ell_b, parameters, False)


def triplet_radial_kernel(r, ell_a, ell_b, parameters=D1S):
    """Integral dz (1-z^2) P'_la P'_lb V_S1, with no j factors; MeV."""
    return _radial_kernel(r, ell_a, ell_b, parameters, True)


def j0_radial_kernel(r, kappa_a, kappa_b, parameters=D1S, spin_channel="full"):
    """Symmetric B_ab with Delta_a(r,r')=-sum_b d_b B_ab K_b; MeV.

    Contains both J=0 spin channels unless ``spin_channel='singlet'``.
    B_ab=I_s/4+sgn(kappa_a*kappa_b) I_t/(d_a*d_b).
    The exchange factor is already included; do not antisymmetrize again.
    """
    la, lb = orbital_l(kappa_a), orbital_l(kappa_b)
    if spin_channel not in ("full", "singlet"):
        raise ValueError("spin_channel must be 'full' or 'singlet'.")
    result = singlet_radial_kernel(r, la, lb, parameters) / 4.0
    if spin_channel == "full":
        result += (np.sign(kappa_a*kappa_b) / (4*abs(kappa_a*kappa_b))
                   * triplet_radial_kernel(r, la, lb, parameters))
    return result


class GognyD1SPairing:
    """Precomputed finite-range antisymmetric J=0 functional, one species.

    ``basis_upper[kappa]`` is shape (n_r, dimension), containing reduced
    radial functions u(r), with normalization integral u_i u_j dr=delta_ij
    in a purely upper basis.  In a full Dirac basis upper/lower components
    together are normalized; zero upper columns for lower basis states are
    allowed.  The input matrices must use the same basis and have shape
    (dimension, dimension).  Neutrons/protons must be applied separately.

    ``component_mode='upper'`` neglects lower components in pairing.
    ``component_mode='long2010_radial'`` uses K=GG+FF, the same large-
    component angular kernel for both vertices, and a common radial field
    on G and F, as printed in Long's radial Eqs. (26-30).
    ``component_mode='dirac_singlet'`` is a diagnostic using the actual
    angular momenta of separate GG/FF singlet vertices.  It requires
    ``spin_channel='singlet'`` and is not a full relativistic pp tensor.
    All modes require basis_lower except upper.  The default spin_channel
    is 'full'; 'singlet' deliberately drops the S=1,L=1 part of J=0.
    """

    def __init__(self, r, weights, basis_upper, *, basis_lower=None,
                 component_mode="long2010_radial", spin_channel="full", strength=1.0, parameters=D1S):
        self.r = np.array(r, dtype=float, copy=True)
        self.weights = np.array(weights, dtype=float, copy=True)
        if (self.r.ndim != 1 or len(self.r) < 2 or self.weights.shape != self.r.shape
                or not np.all(np.isfinite(self.r)) or np.any(self.r < 0)
                or np.any(np.diff(self.r) <= 0)
                or not np.all(np.isfinite(self.weights)) or np.any(self.weights < 0)
                or not np.any(self.weights > 0)):
            raise ValueError("Require increasing r>=0 and matching nonnegative quadrature weights.")
        if component_mode not in ("upper", "long2010_radial", "dirac_singlet"):
            raise ValueError("Unknown Dirac pairing component_mode.")
        if spin_channel not in ("full", "singlet"):
            raise ValueError("spin_channel must be 'full' or 'singlet'.")
        if component_mode == "dirac_singlet" and spin_channel != "singlet":
            raise ValueError("dirac_singlet is a diagnostic and requires spin_channel='singlet'.")
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("Pairing strength multiplier must be finite and nonnegative.")
        if not isinstance(basis_upper, Mapping) or not basis_upper:
            raise ValueError("basis_upper must be a nonempty mapping keyed by kappa.")
        if component_mode != "upper" and (
                not isinstance(basis_lower, Mapping) or basis_lower.keys() != basis_upper.keys()):
            raise ValueError("Two-component pairing requires matching upper/lower basis blocks.")
        self.component_mode = component_mode
        self.spin_channel = spin_channel
        self.strength = float(strength)
        self.parameters = parameters
        self.dimensions = {}
        self.degeneracies = {}
        self._vertices = {}
        for kappa, upper in basis_upper.items():
            ell = orbital_l(kappa)  # Also validates a physical nonzero kappa.
            upper = self._basis_array(upper)
            self.dimensions[kappa] = upper.shape[1]
            self.degeneracies[kappa] = 2 * abs(kappa)
            self._vertices[kappa] = [(ell, np.sign(kappa), upper)]
            if component_mode != "upper":
                lower = self._basis_array(basis_lower[kappa])
                if lower.shape != upper.shape:
                    raise ValueError("Upper/lower component bases must have identical shapes.")
                lower_ell = ell if component_mode == "long2010_radial" else orbital_l(-kappa)
                lower_sign = np.sign(kappa) if component_mode == "long2010_radial" else np.sign(-kappa)
                self._vertices[kappa].append((lower_ell, lower_sign, lower))
        self.ells = tuple(sorted({ell for vertices in self._vertices.values() for ell, _, _ in vertices}))
        self._kernels = {}
        self._triplet_kernels = {}
        for ia, ell_a in enumerate(self.ells):
            for ell_b in self.ells[ia:]:
                kernel = self.strength * singlet_radial_kernel(self.r, ell_a, ell_b, parameters)
                kernel.flags.writeable = False
                self._kernels[ell_a, ell_b] = self._kernels[ell_b, ell_a] = kernel
                if self.spin_channel == "full":
                    triplet = self.strength * triplet_radial_kernel(self.r, ell_a, ell_b, parameters)
                    triplet.flags.writeable = False
                    self._triplet_kernels[ell_a, ell_b] = self._triplet_kernels[ell_b, ell_a] = triplet
        self.r.flags.writeable = self.weights.flags.writeable = False
        self._weight_product = self.weights[:, None] * self.weights[None, :]

    def _basis_array(self, basis):
        if np.iscomplexobj(basis):
            raise ValueError("This time-reversal-invariant implementation requires real basis functions.")
        result = np.array(basis, dtype=float, copy=True)
        if (result.ndim != 2 or result.shape[0] != len(self.r) or result.shape[1] == 0
                or not np.all(np.isfinite(result))):
            raise ValueError("Radial bases must be finite arrays of shape (len(r), positive dimension).")
        result.flags.writeable = False
        return result

    def _validated_blocks(self, matrices, name):
        if not isinstance(matrices, Mapping) or matrices.keys() != self.dimensions.keys():
            raise ValueError(f"{name} must contain exactly the constructor's kappa blocks.")
        result = {}
        for kappa, dimension in self.dimensions.items():
            if np.iscomplexobj(matrices[kappa]):
                raise ValueError(f"{name} must be real symmetric matrices.")
            matrix = np.asarray(matrices[kappa], dtype=float)
            if (matrix.shape != (dimension, dimension) or not np.all(np.isfinite(matrix))
                    or not np.allclose(matrix, matrix.T, atol=1e-11, rtol=1e-10)):
                raise ValueError(f"Invalid real symmetric {name} matrix for kappa={kappa}.")
            result[kappa] = (matrix + matrix.T) * 0.5
        return result

    def apply(self, kappa_blocks):
        """Return all nonlocal Delta matrices in MeV for one isospin species.

        Delta_a=-sum_b U_a.T [ww (d_b I_s/4+s_a s_b I_t/d_a) K_b] U_a.
        No occupation threshold, quasiparticle cut or diagonalization is used.
        """
        blocks = self._validated_blocks(kappa_blocks, "kappa")
        sources = {ell: np.zeros((len(self.r), len(self.r))) for ell in self.ells}
        triplet_sources = {ell: np.zeros_like(sources[ell]) for ell in self.ells}
        for kappa, vertices in self._vertices.items():
            factor = self.degeneracies[kappa] / 4.0
            for ell, sign, basis in vertices:
                radial_anomalous = basis @ blocks[kappa] @ basis.T
                sources[ell] += factor * radial_anomalous
                if self.spin_channel == "full":
                    triplet_sources[ell] += sign * radial_anomalous
        fields = {}
        triplet_fields = {}
        for ell_a in self.ells:
            fields[ell_a] = -self._weight_product * sum(
                self._kernels[ell_a, ell_b] * sources[ell_b] for ell_b in self.ells
            )
            if self.spin_channel == "full":
                triplet_fields[ell_a] = -self._weight_product * sum(
                    self._triplet_kernels[ell_a, ell_b] * triplet_sources[ell_b] for ell_b in self.ells
                )
        deltas = {}
        for kappa, vertices in self._vertices.items():
            delta = sum(basis.T @ fields[ell] @ basis for ell, _, basis in vertices)
            if self.spin_channel == "full":
                delta += sum(sign / self.degeneracies[kappa] * basis.T @ triplet_fields[ell] @ basis
                             for ell, sign, basis in vertices)
            deltas[kappa] = (delta + delta.T) * 0.5
        return deltas

    def energy(self, kappa_blocks, delta_blocks=None):
        """E_pair = -1/2 sum_kappa (2j+1) Tr(Delta kappa), in MeV.

        A supplied delta must be generated by this same functional and kappa.
        The optional argument only avoids a repeated application.
        """
        blocks = self._validated_blocks(kappa_blocks, "kappa")
        deltas = (self.apply(blocks) if delta_blocks is None
                  else self._validated_blocks(delta_blocks, "Delta"))
        return float(-0.5 * sum(
            self.degeneracies[kappa] * np.einsum("ij,ji->", deltas[kappa], block)
            for kappa, block in blocks.items()
        ))
