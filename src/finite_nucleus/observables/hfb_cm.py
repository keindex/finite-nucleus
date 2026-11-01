"""Microscopic CM contractions for spherical, time-even canonical HFB states.

Canonical orbitals use (G Omega_kappa, i F Omega_-kappa)/r.  Each magnetic
state has occupation n=v^2 and signed real pair amplitude k=u*v.  The latter
uses the physical time-reversed partner T|a>, not an independently rephased
jm partner.  Momentum is time odd, position time even, so their effective
exchange weights are n_a*n_b+k_a*k_b and n_a*n_b-k_a*k_b, respectively.

All Dirac amplitudes are added before squaring.  The scalar denominators
are the average A, N and Z: this is correction after variation in an HFB
state, not particle-number projection or an expectation of 1/Nhat.
"""

from collections.abc import Mapping

import numpy as np

from finite_nucleus.constants import HBARC
from finite_nucleus.basis.spherical_angular import orbital_l
from .spherical_cm import _dipole_angular


def _grid(r, w):
    r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float)
    if r.ndim != 1 or w.shape != r.shape or r.size < 3:
        raise ValueError("r and w must have equal one-dimensional shapes of length >= 3")
    if (not np.all(np.isfinite(r)) or not np.all(np.isfinite(w))
            or np.any(r <= 0) or np.any(w <= 0) or np.any(np.diff(r) <= 0)):
        raise ValueError("r must be finite, positive, increasing and w finite, positive")
    step = r[1]-r[0]
    omitted_origin = (
        np.isclose(r[0], step, rtol=1e-8, atol=1e-12)
        and np.allclose(np.diff(r), step, rtol=1e-8, atol=1e-12)
        and np.allclose(w[1:-1], step, rtol=1e-8, atol=1e-12)
        and any(np.isclose(w[0], factor*step, rtol=1e-8, atol=1e-12) for factor in (0.5, 1.0))
        and any(np.isclose(w[-1], factor*step, rtol=1e-8, atol=1e-12) for factor in (0.5, 1.0)))
    return r, w, omitted_origin


def _radial_array(value, nr, name):
    value = np.asarray(value, dtype=complex)
    if value.shape != (2, nr) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must have finite shape (2, len(r))")
    return value


def center_of_mass_hfb(orbits_by_species, r, w, mass_number, mass_mev):
    """Return spherical HFB CM energy and mean-square radius corrections.

    orbits_by_species is {0: neutron_orbits, 1: proton_orbits}; an absent
    species may be omitted. Each canonical orbit supplies kappa, radial,
    radial_derivative (or derivative), occupation and pair_amplitude.
    degeneracy is optional and must equal 2*abs(kappa) if present.
    Signed real pair_amplitude is in the physical-time-reversal convention
    used by finite_nucleus.pairing. For a pure HFB vacuum k^2=n(1-n); mixed normal
    equal filling (k=0, 0<n<1) is also supported and explicitly reported.

    radial_p2 is the componentwise action [-d^2/dr^2+l(l+1)/r^2]u, without
    hbar^2. It is required on origin-omitting uniform trapezoid grids and
    preferred elsewhere; Gauss quadrature can instead use radial derivatives.

    The sum of 2|kappa|*occupation must agree with positive mass_number.
    Returned total_position_squared_fm2 is <(sum r_i)^2>, while
    center_position_squared_fm2 divides it by average A squared. Add each
    species' r2_correction to its lab-frame mean-square radius. Missing
    species receive None. Original spherical_cm diagnostic keys are retained;
    the componentwise Long-2006 diagnostic is extended with HFB weights and
    remains separate from the full-Dirac main result.
    """
    r, w, omitted_origin = _grid(r, w)
    if not np.isfinite(mass_number) or mass_number <= 0:
        raise ValueError("mass_number must be a finite positive average particle number")
    if not np.isfinite(mass_mev) or mass_mev <= 0:
        raise ValueError("mass_mev must be a finite positive nucleon mass in MeV")
    if not isinstance(orbits_by_species, Mapping) or any(s not in (0, 1) for s in orbits_by_species):
        raise ValueError("orbits_by_species must map 0 (neutron) / 1 (proton) to orbit lists")

    A = float(mass_number)
    counts, p_direct, r_direct = np.zeros(2), np.zeros(2), np.zeros(2)
    number_variance, purity_defect = np.zeros(2), 0.0
    orbits, groups = [], {}
    for species in (0, 1):
        for entry in orbits_by_species.get(species, ()):
            kappa = entry["kappa"]
            ell = np.array([orbital_l(kappa), orbital_l(-kappa)])
            degeneracy = 2*abs(kappa)
            if entry.get("degeneracy", degeneracy) != degeneracy:
                raise ValueError("degeneracy must be 2*abs(kappa), with equal occupation per m")
            if "species" in entry and entry["species"] != species:
                raise ValueError("Orbit species disagrees with orbits_by_species")
            occupation = float(entry["occupation"])
            amplitude = float(entry["pair_amplitude"])
            if not np.isfinite(occupation) or not 0 <= occupation <= 1:
                raise ValueError("occupation must be finite and between zero and one")
            if not np.isfinite(amplitude) or amplitude**2 > occupation*(1-occupation)+2e-8:
                raise ValueError("Real pair_amplitude must obey k^2 <= occupation*(1-occupation)")
            purity_defect = max(purity_defect, abs(occupation*(1-occupation)-amplitude**2))
            u = _radial_array(entry["radial"], r.size, "radial")
            derivative = entry.get("radial_derivative", entry.get("derivative"))
            du = _radial_array(derivative, r.size, "radial_derivative")
            norm = np.sum(np.abs(u)**2*w)
            if abs(norm-1.0) > 2e-5:
                raise ValueError(f"Canonical orbital norm must be one, received {norm}")
            groups.setdefault((species, kappa), []).append(u)
            counts[species] += degeneracy*occupation
            # Wick number variance per magnetic state: n(1-n)+|k|^2.
            number_variance[species] += degeneracy*(occupation*(1-occupation)+amplitude**2)
            if "radial_p2" in entry:
                p2_u = _radial_array(entry["radial_p2"], r.size, "radial_p2")
                integral = np.sum(u.conj()*p2_u*w)
                if abs(integral.imag) > 1e-9*max(1.0, abs(integral.real)):
                    raise ValueError("Complex <p^2>; check radial_p2 and boundary conditions")
                p_one_body = float(integral.real)
            else:
                if omitted_origin:
                    raise ValueError("radial_p2 is required on an origin-omitting uniform trapezoid grid")
                p_one_body = float(np.sum((np.abs(du)**2+ell[:, None]*(ell[:, None]+1)*np.abs(u/r)**2)*w))
            p_direct[species] += degeneracy*occupation*p_one_body
            r_direct[species] += degeneracy*occupation*np.sum(np.abs(u)**2*(w*r*r))
            orbits.append({"species": species, "kappa": int(kappa), "l": ell,
                           "radial": u, "derivative": du, "n": occupation, "pair": amplitude})

    if abs(np.sum(counts)-A) > 2e-5:
        raise ValueError(f"Canonical average N+Z={np.sum(counts)} disagrees with mass_number={A}")
    for group in groups.values():
        radial = np.stack(group)
        overlap = np.einsum("asi,bsi,i->ab", radial.conj(), radial, w, optimize=True)
        if np.max(np.abs(overlap-np.eye(len(group)))) > 2e-5:
            raise ValueError("Canonical orbitals of the same species and kappa must be orthonormal")

    p_normal, p_pairing = np.zeros(2), np.zeros(2)
    r_normal, r_pairing = np.zeros(2), np.zeros(2)
    p_component_normal, p_component_pairing = np.zeros(2), np.zeros(2)
    for a in orbits:
        for b in orbits:
            if a["species"] != b["species"]:
                continue
            normal_weight, pair_weight = a["n"]*b["n"], a["pair"]*b["pair"]
            if normal_weight == 0 and pair_weight == 0:
                continue
            angular = _dipole_angular(a["kappa"], b["kappa"])
            if not np.any(angular):
                continue
            u_a, u_b = a["radial"], b["radial"]
            r_integral = np.sum(u_a.conj()*u_b*(w*r), axis=1)
            l_difference = (b["l"]*(b["l"]+1)-a["l"]*(a["l"]+1))/2
            p_integral = np.sum(u_a.conj()*(b["derivative"]+l_difference[:, None]*u_b/r)*w, axis=1)
            r_matrix = np.einsum("s,sabc->abc", r_integral, angular, optimize=True)
            p_matrix = -1j*np.einsum("s,sabc->abc", p_integral, angular, optimize=True)
            r_strength, p_strength = np.sum(np.abs(r_matrix)**2), np.sum(np.abs(p_matrix)**2)
            p_components = -1j*p_integral[:, None, None, None]*angular
            component_strength = np.sum(np.abs(p_components)**2)
            species = a["species"]
            p_normal[species] += normal_weight*p_strength
            p_pairing[species] += pair_weight*p_strength
            r_normal[species] += normal_weight*r_strength
            r_pairing[species] += pair_weight*r_strength
            p_component_normal[species] += normal_weight*component_strength
            p_component_pairing[species] += pair_weight*component_strength

    p_exchange, r_exchange = p_normal+p_pairing, r_normal-r_pairing
    p_component_exchange = p_component_normal+p_component_pairing
    p_variance, r_variance = p_direct-p_exchange, r_direct-r_exchange
    p_total, r_total = float(np.sum(p_variance)), float(np.sum(r_variance))
    p_total_componentwise = float(np.sum(p_direct-p_component_exchange))
    if np.any(p_variance < -1e-7) or np.any(r_variance < -1e-7):
        raise ValueError("Negative CM variance; check canonical orbitals, pair phases and quadrature")
    corrections = [None if count == 0 else float(-2*r_variance[s]/(A*count)+r_total/A**2)
                   for s, count in enumerate(counts)]
    return {
        "energy_cm_mev": -HBARC**2*p_total/(2*mass_mev*A),
        "energy_cm_long2006_componentwise_mev": -HBARC**2*p_total_componentwise/(2*mass_mev*A),
        "proton_r2_correction": corrections[1], "neutron_r2_correction": corrections[0],
        "total_momentum_squared_inv_fm2": p_total,
        "total_position_squared_fm2": r_total, "center_position_squared_fm2": r_total/A**2,
        "p_direct_fm_minus2": float(np.sum(p_direct)), "p_exchange_fm_minus2": float(np.sum(p_exchange)),
        "momentum_exchange_long2006_componentwise_inv_fm2": float(np.sum(p_component_exchange)),
        "total_momentum_squared_long2006_componentwise_inv_fm2": p_total_componentwise,
        "momentum_exchange_upper_lower_interference_inv_fm2": float(np.sum(p_exchange-p_component_exchange)),
        "r_direct_fm2": float(np.sum(r_direct)), "r_exchange_fm2": float(np.sum(r_exchange)),
        "p_species_fm_minus2": p_variance.tolist(), "r_species_fm2": r_variance.tolist(),
        "p_normal_exchange_inv_fm2": float(np.sum(p_normal)),
        "p_pairing_contraction_inv_fm2": float(np.sum(p_pairing)),
        "r_normal_exchange_fm2": float(np.sum(r_normal)),
        "r_pairing_contraction_fm2": float(np.sum(r_pairing)),
        "average_neutron_number": float(counts[0]), "average_proton_number": float(counts[1]),
        "average_mass_number": float(np.sum(counts)), "denominator_mass_number": A,
        "particle_number_variance": float(np.sum(number_variance)),
        "canonical_purity_defect": float(purity_defect), "is_ensemble": bool(purity_defect > 2e-8),
        "approximation": "HFB correction after variation with average-particle-number denominators",
        "pair_amplitude_convention": "signed real canonical kappa with physical time-reversed partner",
    }
