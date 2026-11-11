"""Self-consistent spherical PKO/PKA + finite-range Gogny RHFB.

The default solves the full Dirac-Nambu matrix on the stationary branch
connected to the empty Dirac sea. A positive-energy projection is retained
as an explicit diagnostic. Both densities retain off-diagonal matrix elements.
See docs/rhfb_theory.md for the pp component convention and limitations.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh

from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
from finite_nucleus.functionals.parallel_functional import make_spherical_functional
from finite_nucleus.pairing.bogoliubov import solve_bogoliubov
from finite_nucleus.pairing.dirac_bogoliubov import solve_dirac_bogoliubov
from finite_nucleus.pairing.pairing import GognyD1SPairing
from finite_nucleus.basis.spherical_angular import orbital_l


@dataclass
class RHFBResult:
    nucleus: dict
    parameter_set: str
    mode: str
    converged: bool
    iterations: int
    field_residual_mev: float
    pairing_residual_mev: float
    particle_numbers: dict
    chemical_potentials_mev: dict
    energy_no_cm: float
    energy_particle_hole: float
    pairing_energies: dict
    average_pairing_gaps_mev: dict
    energy_cm_microscopic: float
    energy_with_microscopic_cm: float
    neutron_rms_radius: float
    proton_rms_radius: float
    charge_rms_radius: float
    center_of_mass: dict
    direct_energies: dict
    exchange_energies: dict
    canonical_levels: list
    quasiparticle_energies_mev: dict
    diagnostics: dict
    settings: dict
    validation_status: str


def particle_number_variance(normal_blocks, anomalous_blocks):
    """Number variance of a spherical quasifree state, including ensembles.

    For a pure HFB vacuum kappa^2=rho-rho^2; for a zero-pairing fractional
    equal-filling ensemble kappa=0, so its variance is only half the pure
    vacuum value with the same normal density.
    """
    return float(sum(
        2*abs(k)*np.trace(rho @ (np.eye(rho.shape[0])-rho)
                         +anomalous_blocks[k] @ anomalous_blocks[k])
        for k, rho in normal_blocks.items()))


def canonical_states(space, normal, anomalous, hamiltonians, deltas):
    """Simultaneously diagonalize real rho and kappa, preserving signed uv."""
    orbits, levels = {0: [], 1: []}, []
    error = 0.
    for (t, k), rho in normal.items():
        occupation, vectors = eigh(rho, check_finite=False)
        # Kappa commutes with rho for a real time-reversal-invariant vacuum.
        # Resolve its eigenvectors within numerically degenerate rho groups.
        start = 0
        while start < len(occupation):
            stop = start+1
            while stop < len(occupation) and abs(occupation[stop]-occupation[start]) < 1e-10:
                stop += 1
            sub = vectors[:, start:stop]
            _, rotation = eigh(sub.T @ anomalous[t, k] @ sub, check_finite=False)
            vectors[:, start:stop] = sub @ rotation
            start = stop
        nc, kc = vectors.T @ rho @ vectors, vectors.T @ anomalous[t, k] @ vectors
        error = max(error, float(np.max(np.abs(nc-np.diag(np.diag(nc))))),
                    float(np.max(np.abs(kc-np.diag(np.diag(kc))))))
        for index in np.argsort(np.diag(nc))[::-1]:
            occ = float(np.clip(nc[index, index], 0., 1.))
            pair = float(kc[index, index])
            if occ < 1e-14 and abs(pair) < 1e-12:
                continue
            v = vectors[:, index]
            energy = float(v @ hamiltonians[t, k] @ v-space.parameters.M)
            gap = float(v @ deltas[t, k] @ v)
            orbit = space.orbital(t, k, v, occupation=occ, energy=energy+space.parameters.M)
            orbit["pair_amplitude"] = pair
            orbits[t].append(orbit)
            levels.append({"species": "n" if t == 0 else "p", "kappa": k,
                           "degeneracy": 2*abs(k), "occupation": occ, "pair_amplitude": pair,
                           "energy_minus_mass_mev": energy, "gap_mev": gap})
    if error > 2e-8:
        raise RuntimeError(f"rho and kappa cannot share a canonical basis: {error:g}")
    return orbits, levels, error


def solve_rhfb(z=8, n=10, *, parameter_set="PKO2", shells=8, kappa_max=3, spacing=.12, radius=14.4,
               oscillator_length=None, pairing_strength=1., pairing_components=None,
               pairing_spin=None, no_sea="full", pairing_force="gogny_d1s",
               mixing=.3, pairing_mixing=.45, tolerance=2e-6, max_iterations=400,
               pairing_seed=2., backend="auto", threads=1, fock_outer_workers=1, scf="anderson", progress=None, checkpoint=None,
               fock_scale=1., isovector_fock_scale=1.,pion_vertex_scale=1.,rho_tensor_vertex_scale=1.,
               derivative_cusp_correction=True, delta_extension=None, fock_acceleration="auto",
               initial_fields=None, restart_file=None, checkpoint_interval=0, anderson=None,
               energy_tolerance=None, pairing_tolerance=None, number_tolerance=2e-9,
               pairing_strength_n=None, pairing_strength_p=None,
               pairing_seed_n=None, pairing_seed_p=None, pairing_parameters=None):
    """Even spherical systems with exact average N/Z constraints and full Delta.

    ``pairing_strength=0`` gives Hartree-Fock (equal filling for an open shell).
    Pairing defaults to Gogny D1S; ``pairing_force='tmr'`` selects the separate
    Tian-Ma-Ring upper-component singlet force used by DIRHBS.
    The oscillator/basis truncation is physical numerical input, not an energy
    window silently changing with the chemical potential.
    """
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (z, n, max_iterations)):
        raise ValueError("N, Z and max_iterations must be integers")
    if min(z, n) < 2 or z % 2 or n % 2:
        raise ValueError("This time-reversal-invariant solver requires positive even N and Z")
    if (not all(np.isfinite(v) for v in (mixing, pairing_mixing, tolerance, pairing_seed))
            or not 0 < mixing <= 1 or not 0 < pairing_mixing <= 1 or tolerance <= 0
            or max_iterations < 1 or pairing_seed < 0):
        raise ValueError("Invalid iteration settings")
    from . import solver_controls as controls
    controls.validate_controls(locals(), paired=True)
    if checkpoint_interval and checkpoint is None:
        raise ValueError("checkpoint_interval requires a checkpoint output path")
    strengths = {0: pairing_strength if pairing_strength_n is None else pairing_strength_n,
                 1: pairing_strength if pairing_strength_p is None else pairing_strength_p}
    seeds = {0: pairing_seed if pairing_seed_n is None else pairing_seed_n,
             1: pairing_seed if pairing_seed_p is None else pairing_seed_p}
    pp_tolerance = tolerance if pairing_tolerance is None else pairing_tolerance
    if no_sea not in ("full", "projected"):
        raise ValueError("no_sea must be 'full' or 'projected'")
    if pairing_force not in ("gogny_d1s", "tmr"):
        raise ValueError("pairing_force must be 'gogny_d1s' or 'tmr'")
    pairing_components = pairing_components or ("upper" if pairing_force == "tmr" else "long2010_radial")
    pairing_spin = pairing_spin or ("singlet" if pairing_force == "tmr" else "full")
    if pairing_force == "tmr" and (pairing_components != "upper" or pairing_spin != "singlet"):
        raise ValueError("TMR supports only upper components and singlet pairing")
    if scf not in ("linear", "anderson"):
        raise ValueError("scf must be 'linear' or 'anderson'")
    accelerator = controls.make_accelerator(scf, mixing, anderson, pairing_mixing)
    start = perf_counter()
    space = DiracOscillatorBasis(n+z, shells=shells, kappa_max=kappa_max,
                                spacing=spacing, radius=radius, oscillator_length=oscillator_length,parameter_set=parameter_set)
    functional = make_spherical_functional(
        space, mode="rhf", backend=backend, threads=threads, fock_outer_workers=fock_outer_workers,
        fock_scale=fock_scale, isovector_fock_scale=isovector_fock_scale,
        pion_vertex_scale=pion_vertex_scale, rho_tensor_vertex_scale=rho_tensor_vertex_scale,
        derivative_cusp_correction=derivative_cusp_correction, delta_extension=delta_extension, fock_acceleration=fock_acceleration,
    )
    force_parameters = controls.pairing_options(pairing_force, pairing_parameters)
    if pairing_force == "tmr":
        from finite_nucleus.pairing.separable_pairing import SeparablePairing
        pairing = SeparablePairing(space.b, {k: ((shells-orbital_l(k))//2+1, b.shape[-1])
                                            for k, b in space.basis.items()}, strength=1., **force_parameters)
    else:
        from finite_nucleus.pairing.pairing import GognyParameters
        pairing = GognyD1SPairing(space.r, space.w, {k: b[0] for k, b in space.basis.items()},
                             basis_lower={k: b[1] for k, b in space.basis.items()},
                             component_mode=pairing_components, strength=1., spin_channel=pairing_spin,
                             parameters=GognyParameters(**force_parameters))
    # Continue the free sea band instead of relabelling it when a truncated
    # lower-component level crosses zero total Dirac energy during SCF.
    sea_band_counts = {k: int(np.count_nonzero(np.linalg.eigvalsh(h) < 0))
                       for k, h in space.kinetic.items()}
    potentials, ws = controls.initial_fields(space, initial_fields)
    deltas = {(t, k): space.project_local(k, np.array([(seeds[t] if strengths[t] else 0.)*ws, np.zeros_like(ws)]))
              for t, k in potentials}
    restart_identity = controls.checkpoint_identity(space, z, n, "rhb" if functional.fock_scale == 0 else "rhfb",
        fock_scale=functional.fock_scale, isovector_fock_scale=isovector_fock_scale,
        pion_vertex_scale=pion_vertex_scale, rho_tensor_vertex_scale=rho_tensor_vertex_scale,
        derivative_cusp_correction=derivative_cusp_correction, delta_extension=functional.delta_extension.settings(),
        no_sea=no_sea, pairing_force=pairing_force, pairing_parameters=force_parameters,
        pairing_components=pairing_components, pairing_spin=pairing_spin,
        pairing_strength_n=strengths[0], pairing_strength_p=strengths[1])
    if restart_file is not None:
        try:
            potentials, deltas = controls.load_restart(restart_file, restart_identity, space, paired=True)
        except Exception:
            if hasattr(functional, "close"):
                functional.close()
            raise
    setup = perf_counter()
    history, timing = [], {"bogoliubov": 0., "particle_hole": 0., "pairing": 0.}
    for iteration in range(1, max_iterations+1):
        tick = perf_counter()
        states, normal, anomalous, projectors, hamiltonians = {}, {}, {}, {}, {}
        for t, number in ((0, n), (1, z)):
            blocks = {}
            for k in space.kappas:
                h = space.kinetic[k]+potentials[t, k]
                hamiltonians[t, k] = h
                if no_sea == "projected":
                    ev, vectors = eigh(h, check_finite=False)
                    positive = ev > 0.
                    p = vectors[:, positive]
                    projectors[t, k] = p
                    blocks[k] = (np.diag(ev[positive]-space.parameters.M), p.T @ deltas[t, k] @ p)
                else:
                    blocks[k] = (h-space.parameters.M*np.eye(h.shape[0]), deltas[t, k])
            states[t] = (solve_bogoliubov(blocks, number, number_tolerance=number_tolerance) if no_sea == "projected"
                         else solve_dirac_bogoliubov(blocks, number, space.parameters.M,
                             number_tolerance=number_tolerance, sea_band_counts=sea_band_counts))
            for k, block in states[t]["blocks"].items():
                if no_sea == "projected":
                    p = projectors[t, k]
                    normal[t, k] = p @ block["rho"] @ p.T
                    anomalous[t, k] = p @ block["kappa"] @ p.T
                else:
                    normal[t, k], anomalous[t, k] = block["rho"], block["kappa"]
        timing["bogoliubov"] += perf_counter()-tick
        tick = perf_counter()
        fields = functional.evaluate(normal)
        timing["particle_hole"] += perf_counter()-tick
        tick = perf_counter()
        fresh_delta, pair_energies = {}, {}
        for t in (0, 1):
            kappas = {k: anomalous[t, k] for k in space.kappas}
            pp = ({k: strengths[t]*value for k, value in pairing.apply(kappas).items()}
                  if strengths[t] else {k: np.zeros_like(value) for k, value in kappas.items()})
            pair_energies[t] = pairing.energy(kappas, pp)
            fresh_delta.update({(t, k): value for k, value in pp.items()})
        timing["pairing"] += perf_counter()-tick
        residual = max(float(np.max(np.abs(fields.potentials[key]-potentials[key]))) for key in potentials)
        pp_residual = max(float(np.max(np.abs(fresh_delta[key]-deltas[key]))) for key in deltas)
        energy = fields.energy_no_cm+sum(pair_energies.values())
        history.append({"iteration": iteration, "energy_no_cm": energy, "field_residual_mev": residual,
                        "pairing_residual_mev": pp_residual, "pairing_energy_n": pair_energies[0],
                        "pairing_energy_p": pair_energies[1], "lambda_n": states[0]["chemical_potential"],
                        "lambda_p": states[1]["chemical_potential"]})
        if progress:
            progress(history[-1])
        if checkpoint_interval and iteration % checkpoint_interval == 0:
            controls.save_restart(checkpoint, restart_identity, space, potentials, deltas, iteration)
        if residual < tolerance and pp_residual < pp_tolerance and controls.energy_converged(history, energy_tolerance):
            break
        if iteration == max_iterations:
            controls.save_restart(checkpoint, restart_identity, space, potentials, deltas, iteration)
            continue
        if accelerator is not None:
            current = {("ph", *key): value for key, value in potentials.items()}
            current.update({("pp", *key): value for key, value in deltas.items()})
            target = {("ph", *key): value for key, value in fields.potentials.items()}
            target.update({("pp", *key): value for key, value in fresh_delta.items()})
            mixed = accelerator.update(current, target, iteration)
            potentials = {(t, k): value for (kind, t, k), value in mixed.items() if kind == "ph"}
            deltas = {(t, k): value for (kind, t, k), value in mixed.items() if kind == "pp"}
        else:
            for key in potentials:
                potentials[key] += mixing*(fields.potentials[key]-potentials[key])
                deltas[key] += pairing_mixing*(fresh_delta[key]-deltas[key])
    else:
        if hasattr(functional, "close"):
            functional.close()
        raise RuntimeError(f"RHFB did not converge in {max_iterations} iterations: ph={residual:g}, pp={pp_residual:g} MeV")
    iteration_end = perf_counter()
    orbits, levels, canonical_error = canonical_states(space, normal, anomalous, hamiltonians, fresh_delta)
    from finite_nucleus.observables.hfb_cm import center_of_mass_hfb
    cm = center_of_mass_hfb(orbits, space.r, space.w, n+z, space.parameters.M)
    numbers = 4*np.pi*np.sum(space.w*space.r**2*fields.density, axis=1)
    rms = np.sqrt(4*np.pi*np.sum(space.w*space.r**4*fields.density, axis=1)/numbers)
    gaps, diagnostics = {}, {"canonical_offdiagonal_error": canonical_error, "no_sea": no_sea,
                            "gap_weighting": "signed uv over canonical states with expectation of h_D > 0"}
    qp = {}
    for t, label in ((0, "n"), (1, "p")):
        numerator = denominator = 0.
        for level in levels:
            if level["species"] == label and level["energy_minus_mass_mev"] > -space.parameters.M:
                weight = level["degeneracy"]*level["pair_amplitude"]
                numerator += weight*level["gap_mev"]
                denominator += weight
        gaps[label] = float(numerator/denominator) if abs(denominator) > 1e-10 else 0.
        diagnostic_keys = ("number_error", "idempotency_error", "commutator_error_mev", "particle_hole_symmetry_error_mev", "mode",
                           "virtual_sea_particle_number", "dirac_spectral_gap_mev", "canonical_normalization_error",
                           "canonical_pair_symmetry_error", "chemical_potential_evaluations")
        diagnostics[label] = {key: states[t][key] for key in diagnostic_keys if key in states[t]}
        diagnostics[label]["normal_h_commutator_mev"] = max(float(np.max(np.abs(
            normal[t, k] @ hamiltonians[t, k]-hamiltonians[t, k] @ normal[t, k]))) for k in space.kappas)
        diagnostics[label]["particle_number_variance"] = particle_number_variance(
            {k: normal[t, k] for k in space.kappas},
            {k: anomalous[t, k] for k in space.kappas})
        diagnostics[label]["gap_signed_uv_denominator"] = denominator
        fresh_residual = 0.
        sea_coupling = 0.
        for k in space.kappas:
            identity = np.eye(space.kinetic[k].shape[0])
            hfresh = space.kinetic[k]+fields.potentials[t, k]
            ev, basis = eigh(hfresh, check_finite=False)
            if no_sea == "full":
                count = sea_band_counts[k]
                q, p = basis[:, :count], basis[:, count:]
            else:
                q, p = basis[:, ev < 0], basis[:, ev > 0]
            sea_coupling = max(sea_coupling, float(np.linalg.norm(q.T @ fresh_delta[t, k] @ p)))
            normal_h = hfresh-(space.parameters.M+states[t]["chemical_potential"])*identity
            hfb = np.block([[normal_h, fresh_delta[t, k]], [fresh_delta[t, k], -normal_h]])
            generalized = np.block([[normal[t, k], -anomalous[t, k]], [-anomalous[t, k], identity-normal[t, k]]])
            fresh_residual = max(fresh_residual, float(np.max(np.abs(hfb @ generalized-generalized @ hfb))))
        diagnostics[label]["full_fresh_hfb_commutator_mev"] = fresh_residual
        diagnostics[label]["sea_physical_pairing_coupling_frobenius_mev"] = sea_coupling
        qp[label] = {str(k): block.get("physical_quasiparticle_energies", block["quasiparticle_energies"]).tolist()
                     for k, block in states[t]["blocks"].items()}
    if checkpoint is not None:
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"r": space.r, "w": space.w}
        for (t, k), value in normal.items():
            for name, data in (("rho", value), ("kappa", anomalous[t, k]), ("delta", fresh_delta[t, k]), ("h", hamiltonians[t, k])):
                payload[f"{name}_{t}_{k}"] = data
            if no_sea == "projected":
                payload[f"nucleon_projector_{t}_{k}"] = projectors[t, k]
        controls.save_restart(path, restart_identity, space, potentials, deltas, iteration, extras=payload)
    settings = space.settings() | {"pairing_force": "Gogny D1S finite-range J=0", "pairing_strength": pairing_strength,
                "pairing_strength_n": strengths[0], "pairing_strength_p": strengths[1],
                "pairing_seed_n": seeds[0], "pairing_seed_p": seeds[1], "pairing_parameters": force_parameters,
                "initial_fields": controls.initial_options(initial_fields), "restart_file": str(restart_file) if restart_file else None,
                "restart_semantics": "restore fields; rebuild mixer history; iteration count starts at 1",
                "checkpoint_interval": checkpoint_interval, "energy_tolerance": energy_tolerance,
                "pairing_tolerance": pp_tolerance, "number_tolerance": number_tolerance,
                "anderson": controls.anderson_options(anderson) if scf == "anderson" else None,
                "pairing_components": pairing_components, "pairing_spin": pairing_spin, "pairing_seed_mev": pairing_seed,
                "mixing": mixing, "pairing_mixing": pairing_mixing, "tolerance": tolerance,
                "backend": functional.backend, "threads": threads, "fock_outer_workers": fock_outer_workers,
                "requested_thread_budget": functional.requested_thread_budget,
                "fock_inner_threads": functional.inner_threads, "no_sea": no_sea,
                "sea_band_selection": "free_dirac_dimensions" if no_sea == "full" else "positive_energy_projection",
                "sea_band_counts": {str(k): count for k, count in sea_band_counts.items()} if no_sea == "full" else None,
                "fock_scale": functional.fock_scale,
                "isovector_fock_scale": functional.isovector_fock_scale,
                "pion_vertex_scale":pion_vertex_scale,"rho_tensor_vertex_scale":rho_tensor_vertex_scale,
                "delta_extension": functional.delta_extension.settings(),
                "derivative_cusp_correction":derivative_cusp_correction,"derivative_channel_details":fields.derivative_details,
                "fock_acceleration": functional.fock_acceleration, "scf": scf, "scf_statistics": accelerator.statistics if accelerator is not None else {},
                "timings_seconds": timing | {"setup": setup-start, "iterations": iteration_end-setup, "total": perf_counter()-start}}
    if pairing_force == "tmr":
        settings.update(pairing.settings())
    mode = "rhb" if functional.fock_scale == 0 else "rhfb"
    result = RHFBResult({"Z": z, "N": n, "A": z+n}, space.parameters.name, mode, True, iteration,
        residual, pp_residual, {"n": float(numbers[0]), "p": float(numbers[1])},
        {label: float(states[t]["chemical_potential"]) for t, label in ((0, "n"), (1, "p"))},
        energy, fields.energy_no_cm, {"n": pair_energies[0], "p": pair_energies[1]}, gaps,
        cm["energy_cm_mev"], energy+cm["energy_cm_mev"], float(rms[0]), float(rms[1]),
        float(np.sqrt(rms[1]**2+cm["proton_r2_correction"]+.64)), cm, fields.direct_energies,
        fields.exchange_energies, levels, qp, diagnostics, settings,
        f"Self-consistent {mode.upper()} + {settings['pairing_force']} in a Dirac HO basis; "
        "validation applies only to explicitly benchmarked model, basis and no-sea choices")
    if hasattr(functional, "close"):
        functional.close()
    return result, {"r_fm": space.r, "rho_n_fm3": fields.density[0], "rho_p_fm3": fields.density[1]}, history
