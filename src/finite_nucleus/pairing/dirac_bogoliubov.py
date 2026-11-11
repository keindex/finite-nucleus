"""Full Dirac-Nambu stationary branch continuously connected to no-sea HF.

h is the complete real Dirac matrix with rest mass removed. An explicit
sea band dimension preserves its continuation from the free Dirac basis.
Without that dimension, normal states below -M define the sea band.
For each particle-hole pair, select the +E
physical quasiparticle or the -E sea quasiparticle, never both. The resulting
D-column transformation is canonical and stationary in the FULL 2D matrix;
it is not the lowest unrestricted HFB vacuum, which would fill the sea.

Finite pairing can give a small occupation in the normal sea subspace. This
is reported, not erased: removing it would destroy the full stationary and
canonical conditions. Dense LAPACK solves plus sum(V^2) are the root hot
path; densities and matrix diagnostics are formed only at final lambda.

This is an explicit complete-space stationary convention. It has not been
established to reproduce Long's original quasiparticle summation rule:
including negative-energy DWS basis functions does not itself establish
that negative-E sea quasiparticles were retained in the density/pair tensor.
See docs/dirac_bogoliubov.md for the documented model distinction.
"""

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from math import fsum
from numbers import Integral

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from .bogoliubov import _assemble, _diagnostics, _paired_state, _prepare, _zero_pairing


def _hfb_matrix(block, mu):
    dimension = block["h"].shape[0]
    normal = block["h"]-mu*np.eye(dimension)
    return np.block([[normal, block["delta"]], [block["delta"], -normal]])


def _prepare_dirac(blocks, mass_mev, zero_tolerance, gap_tolerance, mu_tolerance,
                   block_degeneracies=None, sea_band_counts=None):
    prepared = _prepare(blocks, zero_tolerance, block_degeneracies)
    if sea_band_counts is not None:
        if not isinstance(sea_band_counts, Mapping) or set(sea_band_counts) != set(prepared):
            raise ValueError("sea_band_counts must provide exactly the normal block keys")
        for key, count in sea_band_counts.items():
            if (isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral)
                    or not 0 <= count <= prepared[key]["h"].shape[0]):
                raise ValueError("sea_band_counts must contain integer dimensions within each block")
    lower_limit = -mass_mev+max(gap_tolerance, 100*mu_tolerance)
    physical_energies = []
    for key, block in prepared.items():
        energies = block["energies"]
        if sea_band_counts is None and np.min(np.abs(energies+mass_mev)) <= 1e-8:
            raise ValueError("Normal Dirac eigenvalue lies at the -mass_mev band boundary")
        sea_count = (int(np.count_nonzero(energies < -mass_mev)) if sea_band_counts is None
                     else int(sea_band_counts[key]))
        block["sea_count"] = sea_count
        block["delta_norm"] = float(np.max(np.abs(eigh(block["delta"], eigvals_only=True, check_finite=False))))
        d = block["delta_norm"]
        physical = energies[sea_count:]
        physical_energies.extend(physical)
        if sea_count:
            sea_edge = energies[sea_count-1]
            if physical.size:
                if physical[0]-sea_edge <= 2*d+gap_tolerance:
                    raise ValueError("Normal Dirac bands are not safely separated relative to the pairing norm")
                # Weyl: sea_min|E| >= mu-s-d; physical_max|E| <=
                # max(q-mu,mu-p)+d. These bounds give this lower limit.
                lower_limit = max(lower_limit, 0.5*(sea_edge+physical[-1])+d+gap_tolerance)
            else:
                lower_limit = max(lower_limit, sea_edge+d+gap_tolerance)
    if not physical_energies:
        raise ValueError("At least one normal positive-energy nucleon state is required")
    return prepared, float(lower_limit), np.asarray(physical_energies)


def _eigensystem(block, mu, minimum_gap):
    hfb = _hfb_matrix(block, mu)
    spectrum, vectors = eigh(hfb, check_finite=False)
    return _select_eigensystem(block, hfb, spectrum, vectors, minimum_gap)


def _select_eigensystem(block, hfb, spectrum, vectors, minimum_gap):
    dimension, sea_count = block["h"].shape[0], block["sea_count"]
    physical_count = dimension-sea_count
    physical_indices = np.arange(dimension, dimension+physical_count)
    sea_indices = np.arange(sea_count)
    selected = np.r_[physical_indices, sea_indices]
    if sea_count and physical_count:
        gap = float(-spectrum[sea_count-1]-spectrum[dimension+physical_count-1])
        if gap < minimum_gap:
            raise RuntimeError(f"Dirac quasiparticle band gap {gap:.6g} MeV is below the required {minimum_gap:.6g}")
    else:
        gap = None
    if sea_count and spectrum[sea_count-1] >= 0:
        raise RuntimeError("A selected sea quasiparticle crossed zero energy")
    u, v = vectors[:dimension, selected], vectors[dimension:, selected]
    return {"hfb": hfb, "spectrum": spectrum, "U": u, "V": v,
            "quasiparticle_energies": spectrum[selected], "selected_eigenvalue_indices": selected,
            "physical_count": physical_count, "dirac_spectral_gap_mev": gap,
            "particle_number": float(block["degeneracy"]*np.sum(v*v))}


def _extra_diagnostics(block, state, physical_count, gap):
    sea_vectors = block["vectors"][:, :block["sea_count"]]
    u, v = state["U"], state["V"]
    if u is None:
        sea_number = float(block["degeneracy"]*np.trace(sea_vectors.T@state["rho"]@sea_vectors))
        normalization_error, symmetry_error = None, None
        physical_u, physical_v = None, None
    else:
        # Squared V overlaps avoid subtractive roundoff in a nearly empty sea.
        sea_number = float(block["degeneracy"]*np.sum((sea_vectors.T@v)**2))
        normalization_error = float(np.max(np.abs(u@u.T+v@v.T-np.eye(u.shape[0]))))
        symmetry_error = float(np.max(np.abs(u@v.T-v@u.T)))
        physical_u, physical_v = u[:, :physical_count], v[:, :physical_count]
    state.update({
        "sea_state_count": block["sea_count"], "physical_state_count": physical_count,
        "physical_quasiparticle_energies": state["quasiparticle_energies"][:physical_count],
        "sea_quasiparticle_energies": state["quasiparticle_energies"][physical_count:],
        "physical_U": physical_u, "physical_V": physical_v,
        "virtual_sea_particle_number": sea_number,
        "physical_subspace_particle_number": state["particle_number"]-sea_number,
        "canonical_normalization_error": normalization_error,
        "canonical_pair_symmetry_error": symmetry_error,
        "dirac_spectral_gap_mev": gap,
    })
    return state


def _state(block, eigensystem):
    state = _paired_state(block, eigensystem)
    state["density_mode"] = "full_dirac_no_sea_stationary_branch"
    state["selected_eigenvalue_indices"] = eigensystem["selected_eigenvalue_indices"]
    # Ordering of a real BdG spectrum provides explicit +/- partners.
    selected = set(eigensystem["selected_eigenvalue_indices"].tolist())
    dimension = block["h"].shape[0]
    state["one_column_per_particle_hole_pair"] = all(
        (index in selected)+(2*dimension-1-index in selected) == 1 for index in range(dimension))
    return _extra_diagnostics(block, state, eigensystem["physical_count"], eigensystem["dirac_spectral_gap_mev"])


def _normal_state(block, mu, occupations, minimum_gap):
    energies, vectors = block["energies"], block["vectors"]
    dimension, sea_count = energies.size, block["sea_count"]
    xi, occupations = energies-mu, np.asarray(occupations, dtype=float)
    if np.any(occupations[:sea_count] != 0):
        raise ValueError("The normal no-sea branch cannot occupy Dirac sea states")
    physical = np.arange(sea_count, dimension)
    physical = physical[np.argsort(np.abs(xi[physical]), kind="stable")]
    order = np.r_[physical, np.arange(sea_count)]
    fractional = bool(np.any((occupations > 0) & (occupations < 1)))
    rho = (vectors*occupations)@vectors.T
    pairing = np.zeros_like(rho)
    if fractional:
        u, v = None, None
    else:
        u = (vectors*np.sqrt(1-occupations))[:, order]
        v = (vectors*np.sqrt(occupations))[:, order]
    spectrum = np.sort(np.r_[xi, -xi])
    selected_energies = np.r_[np.abs(xi[physical]), xi[:sea_count]]
    if sea_count and physical.size:
        gap = float(np.min(-xi[:sea_count])-np.max(np.abs(xi[physical])))
        if gap < minimum_gap:
            raise RuntimeError("Normal no-sea branch has no separated Dirac quasiparticle bands at its chemical potential")
    else:
        gap = None
    state = {"rho": rho, "kappa": pairing, "U": u, "V": v,
             "quasiparticle_energies": selected_energies, "spectrum": spectrum,
             "canonical_basis": vectors.copy(), "occupations": occupations.copy(),
             "degeneracy": block["degeneracy"],
             "particle_number": float(block["degeneracy"]*np.sum(occupations)),
             "is_ensemble": fractional, "quasiparticle_representation_matches_density": not fractional,
             "density_mode": "no_sea_equal_filling_ensemble" if fractional else "no_sea_hartree_fock",
             "one_column_per_particle_hole_pair": None if fractional else True,
             **_diagnostics(_hfb_matrix(block, mu), rho, pairing, spectrum)}
    return _extra_diagnostics(block, state, physical.size, gap)


def _assemble_dirac(states, mu, target, mode, evaluations, iterations, lower_limit):
    result = _assemble(states, mu, target, mode, evaluations, iterations)
    gaps = [state["dirac_spectral_gap_mev"] for state in states.values() if state["dirac_spectral_gap_mev"] is not None]
    result.update({
        "virtual_sea_particle_number": float(sum(state["virtual_sea_particle_number"] for state in states.values())),
        "physical_subspace_particle_number": float(sum(state["physical_subspace_particle_number"] for state in states.values())),
        "dirac_spectral_gap_mev": min(gaps) if gaps else None,
        "chemical_potential_lower_bound_mev": lower_limit,
        "no_sea_branch": "full stationary branch connected to the unpaired empty-sea vacuum",
    })
    for key in ("canonical_normalization_error", "canonical_pair_symmetry_error"):
        errors = [state[key] for state in states.values() if state[key] is not None]
        result[key] = max(errors) if errors else None
    if not result["is_ensemble"] and max(result["idempotency_error"],
                                          result["canonical_normalization_error"],
                                          result["canonical_pair_symmetry_error"]) > 1e-7:
        raise RuntimeError("Selected no-sea columns are not canonical; an unresolved zero-mode degeneracy may be present")
    if result["commutator_error_mev"] > 1e-7:
        raise RuntimeError("Selected no-sea density is not stationary in the complete Dirac-Nambu matrix")
    return result


def _zero_dirac(prepared, target, degeneracy_tolerance, lower_limit, minimum_gap):
    projected = {}
    for kappa, block in prepared.items():
        physical = block["energies"][block["sea_count"]:]
        if physical.size:
            projected[kappa] = {"h": np.diag(physical), "delta": np.zeros((physical.size, physical.size)),
                                "energies": physical, "vectors": np.eye(physical.size),
                                "degeneracy": block["degeneracy"], "normal": True}
    filling = _zero_pairing(projected, target, degeneracy_tolerance)
    mu = max(filling["chemical_potential"], lower_limit)
    full_occupations = {}
    for kappa, block in prepared.items():
        occupations = np.zeros(block["h"].shape[0])
        if kappa in filling["blocks"]:
            occupations[block["sea_count"]:] = filling["blocks"][kappa]["occupations"]
        physical = block["energies"][block["sea_count"]:]
        f = occupations[block["sea_count"]:]
        if np.any((physical < mu-degeneracy_tolerance) & (f < 1)):
            raise RuntimeError("The requested normal filling requires a chemical potential below the safe no-sea branch bound")
        full_occupations[kappa] = occupations
    states = {kappa: _normal_state(block, mu, full_occupations[kappa], minimum_gap)
              for kappa, block in prepared.items()}
    mode = "zero_pairing_no_sea_equal_filling" if filling["is_ensemble"] else "zero_pairing_no_sea_hartree_fock"
    return _assemble_dirac(states, mu, target, mode, 0, 0, lower_limit)


def _normal_crossing(prepared, target, mu, tolerance, minimum_gap):
    nearby = [float(energy) for block in prepared.values() if block["normal"]
              for energy in block["energies"][block["sea_count"]:] if abs(energy-mu) <= tolerance]
    if not nearby:
        return None
    mu = float(np.mean(nearby))
    states, occupations, active, capacity, base_number = {}, {}, {}, 0, 0.0
    for kappa, block in prepared.items():
        if not block["normal"]:
            states[kappa] = _state(block, _eigensystem(block, mu, minimum_gap))
            base_number += states[kappa]["particle_number"]
        else:
            energies = block["energies"]
            physical = np.arange(energies.size) >= block["sea_count"]
            active[kappa] = physical & (np.abs(energies-mu) <= tolerance)
            occupations[kappa] = (physical & (energies < mu-tolerance)).astype(float)
            capacity += block["degeneracy"]*np.count_nonzero(active[kappa])
            base_number += block["degeneracy"]*np.sum(occupations[kappa])
    if capacity == 0:
        return None
    fraction = (target-base_number)/capacity
    if not 0 <= fraction <= 1:
        return None
    for kappa, occupation in occupations.items():
        occupation[active[kappa]] = fraction
        states[kappa] = _normal_state(prepared[kappa], mu, occupation, minimum_gap)
    return states, mu


def _canonical_number_residual(prepared, states, mu, target):
    """Count particles relative to integer normal filling without N-N cancellation.

    In the normal eigenbasis, canonical completeness gives occupied-state
    V norms as 1 minus U norms. Sum only the small hole/particle norms
    before adding the integer filling error. The empty set includes the
    entire Dirac sea, so virtual sea density is retained. No density or
    anomalous matrix is modified by this alternative scalar evaluation.
    """
    filling, corrections = 0, []
    for key, block in prepared.items():
        occupied = (np.arange(block['energies'].size) >= block['sea_count']) & (block['energies'] < mu)
        q, state, weight = block['vectors'], states[key], block['degeneracy']
        filling += weight*int(np.count_nonzero(occupied))
        particles = q[:, ~occupied].T @ state['V']
        holes = q[:, occupied].T @ state['U']
        corrections.extend((float(weight*np.sum(particles*particles)),
                            -float(weight*np.sum(holes*holes))))
    return fsum([float(filling)-target, *corrections])


def solve_dirac_bogoliubov(blocks, particle_number, mass_mev, *, number_tolerance=1e-10,
                          chemical_potential_tolerance=1e-12, max_iterations=200,
                          initial_bracket=None, zero_pairing_tolerance=1e-12,
                          degeneracy_tolerance=1e-10, minimum_dirac_gap_mev=1e-6,
                          block_degeneracies=None, chemical_potential_hint=None, block_workers=1,
                          block_backend='scipy', block_driver='evr', number_residual_mode='trace',
                          sea_band_counts=None):
    """Full empty-sea Dirac-Nambu solution, optionally parallel across blocks.

    SciPy evaluates every complete spectrum with the same branch selector.
    Ordered block maps preserve the particle-number summation order.
    """
    if isinstance(block_workers, bool) or not isinstance(block_workers, Integral) or not 1 <= block_workers <= 64:
        raise ValueError('block_workers must be an integer from 1 through 64')
    if block_backend not in ('auto','python','scipy','fortran') or block_driver not in ('evr','evd'):
        raise ValueError('Use scipy with evr or evd')
    if number_residual_mode not in ('trace', 'canonical'):
        raise ValueError('number_residual_mode must be trace or canonical')
    options = dict(number_tolerance=number_tolerance, chemical_potential_tolerance=chemical_potential_tolerance,
        max_iterations=max_iterations, initial_bracket=initial_bracket, zero_pairing_tolerance=zero_pairing_tolerance,
        degeneracy_tolerance=degeneracy_tolerance, minimum_dirac_gap_mev=minimum_dirac_gap_mev,
        block_degeneracies=block_degeneracies, chemical_potential_hint=chemical_potential_hint,
        number_residual_mode=number_residual_mode, sea_band_counts=sea_band_counts)
    if block_driver == 'evd':
        from .dirac_blocks_native import DiracBlockBatch
        batch = DiracBlockBatch(int(block_workers), block_driver)
        return _solve_dirac_bogoliubov(blocks, particle_number, mass_mev, eigen_batch=batch.evaluate, **options)
    if block_workers == 1:
        return _solve_dirac_bogoliubov(blocks, particle_number, mass_mev, **options)
    with ThreadPoolExecutor(max_workers=int(block_workers), thread_name_prefix='dirac-block') as pool:
        return _solve_dirac_bogoliubov(blocks, particle_number, mass_mev, block_map=pool.map, **options)


def _solve_dirac_bogoliubov(blocks, particle_number, mass_mev, *, number_tolerance=1e-10,
                          chemical_potential_tolerance=1e-12, max_iterations=200,
                          initial_bracket=None, zero_pairing_tolerance=1e-12,
                          degeneracy_tolerance=1e-10, minimum_dirac_gap_mev=1e-6,
                          block_degeneracies=None, chemical_potential_hint=None, block_map=map, eigen_batch=None,
                          number_residual_mode='trace', sea_band_counts=None):
    """Solve full real Dirac-Nambu blocks without filling the Dirac sea.

    blocks[kappa]=(h,Delta) uses the complete Dirac basis and h minus M, in
    MeV. By default the normal cutoff h=-mass_mev fixes each sea band count.
    ``sea_band_counts`` instead supplies the free-Dirac dimensions, keeping
    the separated band empty through a zero total-energy crossing. The
    normal and quasiparticle band gap guards remain mandatory. Selection
    is by that fixed count, NOT a fixed quasiparticle-energy cutoff: take
    the D-Nsea smallest positive E and Nsea deepest negative E. The final
    U,V have D columns, physical first and sea second. Their signed energies
    are quasiparticle_energies; physical_quasiparticle_energies and physical_U/V
    are separate. rho and kappa retain full Dirac dimensions.

    By default integer keys are spherical kappa, with degeneracy 2*abs(key).
    ``block_degeneracies`` supplies explicit counts for integer-labelled
    nonspherical blocks; axial positive-Omega/parity blocks each have count 2.

    A finite ``chemical_potential_hint`` starts an expanding bracket near a
    previous solution. It changes only root search, never the eigenstate
    selection or tolerances; the bracket respects the safe no-sea bound.

    Pairing sign conventions match solve_bogoliubov. Tiny virtual sea density
    is retained and reported. Complete-space stationarity and canonical
    errors are returned. Zero pairing fills only normal h>-M states, with
    explicit equal filling if necessary. Nonzero pairing requires an
    interior target number. A target inaccessible on the safely separated
    no-sea branch raises rather than crossing or refilling the sea band.
    """
    scalars = (particle_number, mass_mev, number_tolerance, chemical_potential_tolerance,
               zero_pairing_tolerance, degeneracy_tolerance, minimum_dirac_gap_mev)
    if not all(np.isfinite(value) for value in scalars):
        raise ValueError("Particle number, mass and numerical tolerances must be finite")
    if mass_mev <= 0 or number_tolerance <= 0 or chemical_potential_tolerance <= 0 or minimum_dirac_gap_mev <= 0:
        raise ValueError("Mass, number/mu tolerances and minimum Dirac gap must be positive")
    if zero_pairing_tolerance < 0 or degeneracy_tolerance < 0 or max_iterations < 1:
        raise ValueError("Nonnegative pairing/degeneracy tolerances and positive max_iterations are required")
    if chemical_potential_hint is not None:
        if isinstance(chemical_potential_hint, (bool, np.bool_)) or not np.isfinite(chemical_potential_hint):
            raise ValueError('chemical_potential_hint must be finite')
        if initial_bracket is not None:
            raise ValueError('Use either chemical_potential_hint or initial_bracket')
    prepared, lower_limit, physical_energies = _prepare_dirac(
        blocks, mass_mev, zero_pairing_tolerance, minimum_dirac_gap_mev,
        chemical_potential_tolerance, block_degeneracies, sea_band_counts)
    capacity = sum(block["degeneracy"]*(block["h"].shape[0]-block["sea_count"]) for block in prepared.values())
    target = float(particle_number)
    if not 0 <= target <= capacity:
        raise ValueError(f"particle_number must lie in normal nucleon-space capacity [0,{capacity}]")
    if all(block["normal"] for block in prepared.values()):
        return _zero_dirac(prepared, target, degeneracy_tolerance, lower_limit, minimum_dirac_gap_mev)
    if target == 0 or target == capacity:
        raise ValueError("A nonzero fixed pairing field requires an interior no-sea particle number")

    evaluations, cached_mu, cached = 0, None, None

    def evaluate(mu):
        nonlocal evaluations, cached_mu, cached
        if mu < lower_limit:
            raise RuntimeError("Chemical potential left the guaranteed no-sea band-separation interval")
        if mu != cached_mu:
            if eigen_batch is None:
                cached = dict(block_map(lambda item: (item[0], _eigensystem(item[1], mu, minimum_dirac_gap_mev)), prepared.items()))
            else:
                cached = eigen_batch(prepared, mu, minimum_dirac_gap_mev)
            cached_mu = mu
            evaluations += 1
        if number_residual_mode == 'canonical':
            return _canonical_number_residual(prepared, cached, mu, target)
        return sum(state["particle_number"] for state in cached.values())-target

    # Brent revisits bracket endpoints. Keep their scalar residuals, not
    # multiple large eigensystems; evaluate(mu) below refreshes final U,V.
    residuals = {}

    def residual_at(mu):
        if mu not in residuals:
            residuals[mu] = evaluate(mu)
        return residuals[mu]

    scale = max(1.0, float(np.ptp(physical_energies)), max(block["delta_norm"] for block in prepared.values()))
    if chemical_potential_hint is not None:
        scale = .25
        center = max(float(chemical_potential_hint), lower_limit)
        lower, upper = max(center-scale, lower_limit), center+scale
    elif initial_bracket is None:
        lower = max(float(np.min(physical_energies)-scale), lower_limit)
        upper = max(float(np.max(physical_energies)+scale), lower+scale)
    else:
        lower, upper = map(float, initial_bracket)
        if not np.isfinite(lower+upper) or not lower_limit <= lower < upper:
            raise ValueError(f"initial_bracket must be finite, increasing, and above the safe lower limit {lower_limit:.9g} MeV")
    for _ in range(60):
        f_lower, f_upper = residual_at(lower), residual_at(upper)
        if f_lower <= 0 <= f_upper:
            break
        if f_lower > 0:
            if lower == lower_limit:
                raise RuntimeError("Requested particle number cannot be bracketed above the safe no-sea chemical-potential lower bound")
            lower = max(lower_limit, lower-2*scale)
        if f_upper < 0:
            upper += 2*scale
        scale *= 2
    else:
        raise RuntimeError("Could not bracket the particle number on the separated no-sea branch")
    mu, root = brentq(residual_at, lower, upper, xtol=chemical_potential_tolerance,
                     rtol=4*np.finfo(float).eps, maxiter=max_iterations, full_output=True)
    residual = evaluate(mu)
    states, mode = None, "full_dirac_no_sea_hfb"
    if abs(residual) > number_tolerance:
        crossing = _normal_crossing(prepared, target, mu,
                                    max(degeneracy_tolerance, 100*chemical_potential_tolerance), minimum_dirac_gap_mev)
        if crossing is None:
            raise RuntimeError(f"No-sea HFB number residual {residual:.6g}; unresolved unpaired zero-mode discontinuity")
        states, mu = crossing
        mode = "full_dirac_no_sea_hfb_with_normal_equal_filling"
    if states is None:
        states = dict(block_map(lambda item: (item[0], _state(item[1], cached[item[0]])), prepared.items()))
    iterations = 0 if mu in (lower, upper) else int(root.iterations)
    result = _assemble_dirac(states, mu, target, mode, evaluations, iterations, lower_limit)
    result['number_residual_mode'] = number_residual_mode
    result['root_number_residual'] = float(residual)
    if abs(result["number_error"]) > number_tolerance:
        raise RuntimeError(f"No-sea HFB particle-number residual {result['number_error']:.6g} exceeds tolerance")
    return result
