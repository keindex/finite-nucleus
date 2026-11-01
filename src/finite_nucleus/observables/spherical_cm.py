"""Microscopic center-of-mass corrections for spherical closed-shell Slater states.

Radial spinors follow (G Omega_kappa, i F Omega_-kappa)/r, with
integral (|G|^2+|F|^2) dr = 1.  Orbit entries represent complete j shells;
the magnetic-state exchange sums are performed explicitly once.

The main one-body and exchange contractions use full Dirac matrix elements
in the general Slater-determinant expression of Long, Van Giai and Meng,
arXiv:nucl-th/0608009, Appendix A, Eq. (A2).  The momentum
matrix uses p=-i grad (fm^-1); hbar*c enters only the final energy in MeV.
No BCS/HFB fractional occupations or pairing contractions are implemented.

A separately named diagnostic follows the componentwise momentum reduction
printed in that paper's Eq. (A6), which has a sum over upper/lower squared
amplitudes and omits their interference.  That printed expression differs
from the full Dirac contraction; its presence does not establish what the
authors' original code evaluated or whether it is an intended approximation.
Radius contractions keep the interference in both versions (cf. Eq. A16).

On a uniform r=h,...,R trapezoid grid, the derivative-squared one-body
integrand omits a nonzero s-wave endpoint contribution h*|u'(0)|^2/2.
Such grids must supply radial_p2 and use integral u*[-u''+l(l+1)u/r^2] dr,
whose regular-origin integrand vanishes.  Finite-nucleus energies produced
by the earlier derivative-squared implementation on that grid require a
new evaluation; their CM numbers and energy discrepancies are superseded.
"""

from functools import lru_cache
from numbers import Integral

import numpy as np
from numpy.polynomial.legendre import leggauss

from finite_nucleus.constants import HBARC
from finite_nucleus.basis.spherical_angular import orbital_l, spinor_spherical_harmonic


@lru_cache(maxsize=128)
def _dipole_angular(kappa_a, kappa_b):
    """A[s,ma,mb,cart]=integral Omega_a,s^dagger rhat_cart Omega_b,s.

For each component the tangential derivative identity is
integral Omega_a^dagger grad_Omega Omega_b =
[1+(l_b(l_b+1)-l_a(l_a+1))/2] A.  Its +1 cancels the -1 from
the derivative of u_b/r, giving the reduced-radial formula used below.
The two lower-component factors i cancel in both R and P matrix elements.
"""
    lmax = max(abs(kappa_a), abs(kappa_b))
    costheta, weights = leggauss(max(16, 2 * lmax + 5))
    nphi = max(32, 4 * lmax + 5)
    theta, phi = np.meshgrid(np.arccos(costheta), 2 * np.pi * np.arange(nphi) / nphi, indexing="ij")
    angular_weights = np.broadcast_to(weights[:, None], theta.shape).ravel() * 2 * np.pi / nphi
    theta, phi = theta.ravel(), phi.ravel()
    unit_vector = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1)
    j2a, j2b = 2 * abs(kappa_a) - 1, 2 * abs(kappa_b) - 1
    result = np.zeros((2, j2a + 1, j2b + 1, 3), dtype=complex)
    for component, sign in enumerate((1, -1)):
        ka, kb = sign * kappa_a, sign * kappa_b
        if abs(orbital_l(ka) - orbital_l(kb)) != 1:
            continue  # Cartesian vector has odd parity and rank one.
        omega_a = np.stack([spinor_spherical_harmonic(ka, m, theta, phi) for m in range(-j2a, j2a + 1, 2)])
        omega_b = np.stack([spinor_spherical_harmonic(kb, m, theta, phi) for m in range(-j2b, j2b + 1, 2)])
        result[component] = np.einsum("aqs,bqs,qc,q->abc", omega_a.conj(), omega_b, unit_vector, angular_weights, optimize=True)
    result.setflags(write=False)
    return result


def center_of_mass(occupied, r, w, mass, A, Z):
    """Return microscopic CM energy and intrinsic mean-square radius shifts.

Each occupied entry supplies species (0 neutron / 1 proton), kappa,
degeneracy=2*abs(kappa), radial[2,nr] and radial_derivative[2,nr].
Radial derivatives must be analytical/basis derivatives of the supplied
spinor, not derivatives of the spherical density.  r is in fm, w are
positive weights for integration in dr, and the common nucleon mass is MeV.

    Optional radial_p2[2,nr] is the analytical/basis action
    -d^2u_s/dr^2 + l_s(l_s+1)*u_s/r^2.  When supplied, it is preferred for
    the one-body <p^2> term.  It is required on uniform trapezoid grids
    r=h,...,R that omit the origin.  Without it, the derivative-squared
    expression is retained for quadrature schemes covering the full radial
    interval, such as Gauss--Legendre integration from zero.

    total_momentum_squared_inv_fm2 = <(sum_i p_i)^2> has units fm^-2.
    total_position_squared_fm2 = <(sum_i r_i)^2>, while
    center_position_squared_fm2 = <R_cm^2> = <(sum_i r_i)^2>/A^2.
    Position variances and proton/neutron radius corrections have units fm^2.
Add each returned radius correction to the corresponding lab-frame <r^2>.
For an absent species its correction is None.  Pairing is not supported.

    energy_cm_long2006_componentwise_mev is a diagnostic of the literal
    momentum component sum in Long et al. Eq. (A6), not a replacement for
    energy_cm_mev.  Only the P exchange contraction changes; radii do not.
"""
    r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float)
    if r.ndim != 1 or w.shape != r.shape or r.size < 3:
        raise ValueError("r and w must be one-dimensional arrays of equal length >= 3")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(w)) or np.any(r <= 0) or np.any(w <= 0) or np.any(np.diff(r) <= 0):
        raise ValueError("r must be positive/increasing and weights positive and finite")
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("mass must be a finite positive nucleon mass in MeV")
    if not isinstance(A, Integral) or not isinstance(Z, Integral) or not A > 0 or not 0 <= Z <= A:
        raise ValueError("A and Z must be integers with A > 0 and 0 <= Z <= A")

    step = r[1] - r[0]
    omitted_origin_trapezoid = (
        np.isclose(r[0], step, rtol=1e-8, atol=1e-12)
        and np.allclose(np.diff(r), step, rtol=1e-8, atol=1e-12)
        and np.allclose(w[1:-1], step, rtol=1e-8, atol=1e-12)
        and any(np.isclose(w[0], factor * step, rtol=1e-8, atol=1e-12) for factor in (0.5, 1.0))
        and any(np.isclose(w[-1], factor * step, rtol=1e-8, atol=1e-12) for factor in (0.5, 1.0))
    )

    orbits = []
    particle_counts = np.zeros(2, dtype=int)
    p_direct, r_direct = np.zeros(2), np.zeros(2)
    for entry in occupied:
        species, kappa = entry["species"], entry["kappa"]
        if species not in (0, 1):
            raise ValueError("species must be 0 (neutron) or 1 (proton)")
        ell = np.array([orbital_l(kappa), orbital_l(-kappa)])
        degeneracy = entry["degeneracy"]
        if degeneracy != 2 * abs(kappa):
            raise ValueError("center_of_mass requires completely filled spherical j shells")
        u = np.asarray(entry["radial"], dtype=complex)
        du = np.asarray(entry["radial_derivative"], dtype=complex)
        if u.shape != (2, r.size) or du.shape != u.shape or not np.all(np.isfinite(u)) or not np.all(np.isfinite(du)):
            raise ValueError("radial and radial_derivative must have finite shape (2, len(r))")
        norm = np.sum(np.abs(u)**2 * w)
        if abs(norm - 1.0) > 2e-5:
            raise ValueError(f"Orbital norm must be one, received {norm}")
        particle_counts[species] += degeneracy
        if "radial_p2" in entry:
            p2_u = np.asarray(entry["radial_p2"], dtype=complex)
            if p2_u.shape != u.shape or not np.all(np.isfinite(p2_u)):
                raise ValueError("radial_p2 must have finite shape (2, len(r))")
            one_body_p2 = np.sum(u.conj() * p2_u * w)
            if abs(one_body_p2.imag) > 1e-9 * max(1.0, abs(one_body_p2.real)):
                raise ValueError("Complex <p^2>; check radial_p2 and boundary conditions")
            p_direct[species] += degeneracy * float(one_body_p2.real)
        else:
            if omitted_origin_trapezoid:
                raise ValueError("radial_p2 is required on an origin-omitting uniform trapezoid grid; |u'|^2 misses the s-wave endpoint")
            p_direct[species] += degeneracy * np.sum((np.abs(du)**2 + ell[:, None] * (ell[:, None] + 1) * np.abs(u / r)**2) * w)
        r_direct[species] += degeneracy * np.sum(np.abs(u)**2 * (w * r * r))
        orbits.append({"species": int(species), "kappa": int(kappa), "radial": u, "derivative": du, "l": ell})
    if list(particle_counts) != [A - Z, Z]:
        raise ValueError(f"Occupied shells contain N,Z={tuple(particle_counts)}, expected {(A-Z, Z)}")

    p_exchange, r_exchange = np.zeros(2), np.zeros(2)
    p_exchange_componentwise = np.zeros(2)
    for a in orbits:
        for b in orbits:
            if a["species"] != b["species"]:
                continue
            angular = _dipole_angular(a["kappa"], b["kappa"])
            u_a, u_b = a["radial"], b["radial"]
            r_integral = np.sum(u_a.conj() * u_b * (w * r), axis=1)
            l_difference = (b["l"] * (b["l"] + 1) - a["l"] * (a["l"] + 1)) / 2
            p_integral = np.sum(u_a.conj() * (b["derivative"] + l_difference[:, None] * u_b / r) * w, axis=1)
            # Sum upper and lower amplitudes BEFORE squaring: interference is
            # part of the full Dirac matrix element. ma/mb are already complete.
            r_matrix = np.einsum("s,sabc->abc", r_integral, angular, optimize=True)
            p_matrix = -1j * np.einsum("s,sabc->abc", p_integral, angular, optimize=True)
            species = a["species"]
            r_exchange[species] += np.sum(np.abs(r_matrix)**2)
            p_exchange[species] += np.sum(np.abs(p_matrix)**2)
            # Literal component sum in Long 2006 Eq. (A6), reported only as
            # an explicitly named diagnostic.  Keep exact amplitudes above.
            p_by_component = -1j * p_integral[:, None, None, None] * angular
            p_exchange_componentwise[species] += np.sum(np.abs(p_by_component)**2)

    p_variance = p_direct - p_exchange
    r_variance = r_direct - r_exchange
    p_total, r_total = float(np.sum(p_variance)), float(np.sum(r_variance))
    p_total_componentwise = float(np.sum(p_direct - p_exchange_componentwise))
    if p_total < -1e-7 or r_total < -1e-7:
        raise ValueError("Negative CM variance; check orbital orthogonality and quadrature")
    corrections = [None if count == 0 else float(-2 * r_variance[s] / (A * count) + r_total / A**2) for s, count in enumerate(particle_counts)]
    return {
        "energy_cm_mev": -HBARC**2 * p_total / (2 * mass * A),
        "energy_cm_long2006_componentwise_mev": -HBARC**2 * p_total_componentwise / (2 * mass * A),
        "proton_r2_correction": corrections[1],
        "neutron_r2_correction": corrections[0],
        "total_momentum_squared_inv_fm2": p_total,
        "total_position_squared_fm2": r_total,
        "center_position_squared_fm2": r_total / A**2,
        "p_direct_fm_minus2": float(np.sum(p_direct)),
        "p_exchange_fm_minus2": float(np.sum(p_exchange)),
        "momentum_exchange_long2006_componentwise_inv_fm2": float(np.sum(p_exchange_componentwise)),
        "total_momentum_squared_long2006_componentwise_inv_fm2": p_total_componentwise,
        "momentum_exchange_upper_lower_interference_inv_fm2": float(np.sum(p_exchange - p_exchange_componentwise)),
        "r_direct_fm2": float(np.sum(r_direct)),
        "r_exchange_fm2": float(np.sum(r_exchange)),
        "p_species_fm_minus2": p_variance.tolist(),
        "r_species_fm2": r_variance.tolist(),
    }
