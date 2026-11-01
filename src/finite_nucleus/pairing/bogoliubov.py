"""Real spherical HFB block diagonalization and particle-number constraint.

For a complete kappa multiplet, h and Delta act on the radial, positive-
energy nucleon basis.  The caller performs the no-sea projection and removes
the rest mass.  This module does not construct a pairing force or iterate h.

Convention: H = [[h-lambda, Delta], [Delta, -h+lambda]].  Positive-energy
columns (U,V) give rho=V V.T and kappa=V U.T.  A positive one-level Delta
therefore gives positive kappa.  With a negative reduced attractive kernel
W the gap convention is Delta=-W*kappa; the reduction must explicitly
account for the 1/2 in Long's raw Vpp formula.  No angular or 1/2 factors
are absorbed into the returned kappa.  The negative-energy projector is
R=[[rho,-kappa],[-kappa,I-rho]].  These are reduced time-reversal blocks;
their symmetric kappa is not the antisymmetric full magnetic-space tensor.

Dense diagonalizations use SciPy/LAPACK, not a Python eigensolver.  Zero
pairing is solved by exact shell filling instead of a discontinuous root.
Fractional equal filling is an ensemble: kappa=0, R is not idempotent, and
no pure-vacuum U/V representation is claimed for its fractional blocks.
"""

from numbers import Integral

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


def _real_symmetric(value, name):
    array = np.asarray(value)
    if np.iscomplexobj(array) and np.any(array.imag != 0):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array.real, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    scale = max(1.0, np.max(np.abs(array)))
    if np.max(np.abs(array-array.T)) > 1e-11*scale:
        raise ValueError(f"{name} must be symmetric")
    return (array+array.T)/2


def _prepare(blocks, zero_pairing_tolerance, block_degeneracies=None):
    if not blocks:
        raise ValueError("At least one kappa block is required")
    prepared = {}
    if block_degeneracies is not None:
        if block_degeneracies.keys() != blocks.keys():
            raise ValueError("Explicit degeneracies must cover exactly the block keys")
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in block_degeneracies.values()):
            raise ValueError("Block degeneracies must be positive integers")
    for kappa, pair in blocks.items():
        if isinstance(kappa, bool) or not isinstance(kappa, Integral) or kappa == 0:
            raise ValueError("Block keys must be nonzero integer kappa values")
        if len(pair) != 2:
            raise ValueError("Each block must be (h, Delta)")
        h, delta = _real_symmetric(pair[0], "h"), _real_symmetric(pair[1], "Delta")
        if h.shape != delta.shape:
            raise ValueError("h and Delta must have the same dimensions")
        is_normal = np.max(np.abs(delta)) <= zero_pairing_tolerance
        if is_normal:
            delta = np.zeros_like(delta)
        energies, vectors = eigh(h, check_finite=False)
        degeneracy = 2*abs(int(kappa)) if block_degeneracies is None else int(block_degeneracies[kappa])
        prepared[int(kappa)] = {"h": h, "delta": delta, "degeneracy": degeneracy,
                                "energies": energies, "vectors": vectors, "normal": is_normal}
    return prepared


def _diagnostics(hfb, rho, pairing, spectrum):
    dimension = rho.shape[0]
    generalized = np.block([[rho, -pairing], [-pairing.T, np.eye(dimension)-rho.T]])
    return {
        "generalized_density": generalized,
        "idempotency_error": float(np.max(np.abs(generalized@generalized-generalized))),
        "commutator_error_mev": float(np.max(np.abs(hfb@generalized-generalized@hfb))),
        "particle_hole_symmetry_error_mev": float(np.max(np.abs(spectrum+spectrum[::-1]))),
    }


def _paired_eigensystem(block, chemical_potential):
    """Only LAPACK and the V norm: the inner particle-number root hot path."""
    h, delta, degeneracy = block["h"], block["delta"], block["degeneracy"]
    dimension = h.shape[0]
    normal = h-chemical_potential*np.eye(dimension)
    hfb = np.block([[normal, delta], [delta, -normal]])
    spectrum, eigenvectors = eigh(hfb, check_finite=False)
    # The upper half is the positive branch even at a zero-mode crossing;
    # an unresolved number discontinuity is handled separately, never hidden.
    positive = eigenvectors[:, dimension:]
    u, v = positive[:dimension], positive[dimension:]
    return {"hfb": hfb, "spectrum": spectrum, "U": u, "V": v,
            "quasiparticle_energies": spectrum[dimension:],
            "particle_number": float(degeneracy*np.sum(v*v))}


def _paired_state(block, eigensystem):
    """Construct densities and expensive diagnostics once at final lambda."""
    u, v = eigensystem["U"], eigensystem["V"]
    spectrum, hfb = eigensystem["spectrum"], eigensystem["hfb"]
    rho = v@v.T
    pairing = v@u.T
    pairing = (pairing+pairing.T)/2
    return {"rho": rho, "kappa": pairing, "U": u, "V": v,
            "quasiparticle_energies": eigensystem["quasiparticle_energies"], "spectrum": spectrum,
            "degeneracy": block["degeneracy"], "particle_number": eigensystem["particle_number"],
            "density_mode": "bogoliubov_vacuum", "is_ensemble": False,
            "quasiparticle_representation_matches_density": True,
            **_diagnostics(hfb, rho, pairing, spectrum)}


def _paired_block(block, chemical_potential):
    return _paired_state(block, _paired_eigensystem(block, chemical_potential))


def _normal_block(block, chemical_potential, occupations):
    energies, vectors, degeneracy = block["energies"], block["vectors"], block["degeneracy"]
    dimension = energies.size
    occupations = np.asarray(occupations, dtype=float)
    rho = (vectors*occupations)@vectors.T
    pairing = np.zeros_like(rho)
    xi = energies-chemical_potential
    order = np.argsort(np.abs(xi), kind="stable")
    fractional = bool(np.any((occupations > 0) & (occupations < 1)))
    if fractional:
        u, v = None, None  # A normal mixed density cannot be a pure HFB vacuum.
    else:
        u = (vectors*np.sqrt(1-occupations))[:, order]
        v = (vectors*np.sqrt(occupations))[:, order]
    normal = block["h"]-chemical_potential*np.eye(dimension)
    hfb = np.block([[normal, np.zeros_like(normal)], [np.zeros_like(normal), -normal]])
    spectrum = np.sort(np.r_[xi, -xi])
    return {"rho": rho, "kappa": pairing, "U": u, "V": v,
            "quasiparticle_energies": np.abs(xi)[order], "spectrum": spectrum,
            "canonical_basis": vectors.copy(), "occupations": occupations.copy(),
            "degeneracy": degeneracy, "particle_number": float(degeneracy*np.sum(occupations)),
            "density_mode": "equal_filling_ensemble" if fractional else "hartree_fock",
            "is_ensemble": fractional, "quasiparticle_representation_matches_density": not fractional,
            **_diagnostics(hfb, rho, pairing, spectrum)}


def _assemble(states, chemical_potential, target, mode, evaluations, iterations):
    number = sum(block["particle_number"] for block in states.values())
    return {"blocks": states, "chemical_potential": float(chemical_potential),
            "particle_number": float(number), "target_particle_number": float(target),
            "number_error": float(number-target), "mode": mode,
            "is_ensemble": any(block["is_ensemble"] for block in states.values()),
            "idempotency_error": max(block["idempotency_error"] for block in states.values()),
            "commutator_error_mev": max(block["commutator_error_mev"] for block in states.values()),
            "particle_hole_symmetry_error_mev": max(block["particle_hole_symmetry_error_mev"] for block in states.values()),
            "chemical_potential_evaluations": evaluations, "root_iterations": iterations}


def _zero_pairing(prepared, target, degeneracy_tolerance):
    levels = sorted((float(energy), kappa, index, block["degeneracy"])
                    for kappa, block in prepared.items() for index, energy in enumerate(block["energies"]))
    occupations = {kappa: np.zeros(block["energies"].size) for kappa, block in prepared.items()}
    remaining, position, last_filled = float(target), 0, None
    fermi_energy = None
    while position < len(levels):
        end = position+1
        while end < len(levels) and abs(levels[end][0]-levels[position][0]) <= degeneracy_tolerance:
            end += 1
        group = levels[position:end]
        capacity = sum(level[3] for level in group)
        fraction = min(1.0, max(0.0, remaining/capacity))
        for energy, kappa, index, _ in group:
            occupations[kappa][index] = fraction
        if 0 < fraction < 1:
            fermi_energy = sum(energy*g for energy, _, _, g in group)/capacity
        elif fraction == 1:
            last_filled = group[-1][0]
        remaining -= fraction*capacity
        position = end
    if fermi_energy is None:
        occupied_energies = [energy for energy, kappa, index, _ in levels if occupations[kappa][index] == 1]
        empty_energies = [energy for energy, kappa, index, _ in levels if occupations[kappa][index] == 0]
        scale = max(1.0, levels[-1][0]-levels[0][0])
        if not occupied_energies:
            fermi_energy = levels[0][0]-scale
        elif not empty_energies:
            fermi_energy = levels[-1][0]+scale
        else:
            fermi_energy = (last_filled+min(empty_energies))/2
    states = {kappa: _normal_block(block, fermi_energy, occupations[kappa]) for kappa, block in prepared.items()}
    mode = "zero_pairing_equal_filling" if any(state["is_ensemble"] for state in states.values()) else "zero_pairing_hartree_fock"
    return _assemble(states, fermi_energy, target, mode, 0, 0)


def _normal_crossing(prepared, target, chemical_potential, energy_tolerance):
    """Resolve a number jump from an exactly unpaired h eigenlevel, if any."""
    nearby = [float(energy) for block in prepared.values() if block["normal"]
              for energy in block["energies"] if abs(energy-chemical_potential) <= energy_tolerance]
    if not nearby:
        return None
    mu = float(np.mean(nearby))
    states, occupations, active, capacity = {}, {}, {}, 0
    base_number = 0.0
    for kappa, block in prepared.items():
        if not block["normal"]:
            states[kappa] = _paired_block(block, mu)
            base_number += states[kappa]["particle_number"]
        else:
            active[kappa] = np.abs(block["energies"]-mu) <= energy_tolerance
            occupations[kappa] = (block["energies"] < mu-energy_tolerance).astype(float)
            capacity += block["degeneracy"]*np.count_nonzero(active[kappa])
            base_number += block["degeneracy"]*np.sum(occupations[kappa])
    fraction = (target-base_number)/capacity
    if not 0 <= fraction <= 1:
        return None
    for kappa, occupation in occupations.items():
        occupation[active[kappa]] = fraction
        states[kappa] = _normal_block(prepared[kappa], mu, occupation)
    return states, mu


def solve_bogoliubov(blocks, particle_number, *, number_tolerance=1e-10,
                     chemical_potential_tolerance=1e-12, max_iterations=200,
                     initial_bracket=None, zero_pairing_tolerance=1e-12,
                     degeneracy_tolerance=1e-10):
    """Solve real symmetric spherical HFB blocks at fixed average number.

    blocks maps nonzero integer kappa to (h,Delta), each in MeV.  h is an
    already projected nucleon-space matrix with rest mass removed.  The
    number is sum_kappa 2|kappa| Tr(rho_kappa); returned matrices have NO
    degeneracy factors absorbed into them.  U,V columns are positive-E states.

    Returns a dict containing blocks, chemical_potential, number_error and
    structural diagnostics.  Fractional zero-pairing blocks have U=V=None
    and explicit occupations/canonical_basis.  An unresolved zero-mode
    discontinuity raises RuntimeError instead of claiming number convergence.
    Empty/full targets with nonzero imposed Delta have no finite-lambda
    solution and are rejected.  This is an inner fixed-field solver, not a
    self-consistent RHFB iteration or a pairing-force implementation.
    """
    if not np.isfinite(particle_number):
        raise ValueError("particle_number must be finite")
    if not number_tolerance > 0 or not chemical_potential_tolerance > 0 or max_iterations < 1:
        raise ValueError("Positive numerical tolerances and max_iterations are required")
    if not zero_pairing_tolerance >= 0 or not degeneracy_tolerance >= 0:
        raise ValueError("Pairing and degeneracy tolerances must be nonnegative")
    prepared = _prepare(blocks, zero_pairing_tolerance)
    capacity = sum(block["degeneracy"]*block["h"].shape[0] for block in prepared.values())
    target = float(particle_number)
    if not 0 <= target <= capacity:
        raise ValueError(f"particle_number must be between zero and capacity {capacity}")
    if all(block["normal"] for block in prepared.values()):
        return _zero_pairing(prepared, target, degeneracy_tolerance)
    if target == 0 or target == capacity:
        raise ValueError("A nonzero fixed pairing field requires an interior particle number for finite chemical potential")

    evaluations = 0
    cached_mu, cached_eigensystems = None, None

    def evaluate(mu):
        nonlocal evaluations, cached_mu, cached_eigensystems
        if cached_mu != mu:
            cached_eigensystems = {kappa: _paired_eigensystem(block, mu) for kappa, block in prepared.items()}
            cached_mu = mu
            evaluations += 1
        return sum(state["particle_number"] for state in cached_eigensystems.values())-target

    energies = np.concatenate([block["energies"] for block in prepared.values()])
    scale = max(1.0, float(np.ptp(energies)), max(float(np.linalg.norm(block["delta"], ord=2)) for block in prepared.values()))
    if initial_bracket is None:
        lower, upper = float(energies.min()-scale), float(energies.max()+scale)
    else:
        lower, upper = map(float, initial_bracket)
        if not np.isfinite(lower+upper) or not lower < upper:
            raise ValueError("initial_bracket must contain two finite increasing values")
    for _ in range(60):
        if evaluate(lower) <= 0 <= evaluate(upper):
            break
        lower, upper = lower-2*scale, upper+2*scale
        scale *= 2
    else:
        raise RuntimeError("Could not bracket the HFB particle-number constraint")

    mu, root = brentq(evaluate, lower, upper, xtol=chemical_potential_tolerance,
                      rtol=4*np.finfo(float).eps, maxiter=max_iterations, full_output=True)
    residual = evaluate(mu)
    states, mode = None, "hfb"
    if abs(residual) > number_tolerance:
        crossing = _normal_crossing(prepared, target, mu, max(degeneracy_tolerance, 100*chemical_potential_tolerance))
        if crossing is None:
            raise RuntimeError(f"HFB number residual {residual:.6g} exceeds tolerance; possible unpaired zero-mode discontinuity")
        states, mu = crossing
        mode = "hfb_with_normal_equal_filling"
    if states is None:
        states = {kappa: _paired_state(block, cached_eigensystems[kappa]) for kappa, block in prepared.items()}
    iterations = 0 if mu in (lower, upper) else int(root.iterations)
    result = _assemble(states, mu, target, mode, evaluations, iterations)
    if abs(result["number_error"]) > number_tolerance:
        raise RuntimeError(f"HFB number residual {result['number_error']:.6g} exceeds tolerance")
    return result
